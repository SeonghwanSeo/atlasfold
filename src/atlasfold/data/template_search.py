"""Search PDB SEQRES for per-chain AtlasFold-M templates."""

from __future__ import annotations

import gzip
import io
import json
import logging
import re
import shutil
import tempfile
import threading
import zlib
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import gemmi
import numpy as np
from huggingface_hub import hf_hub_download

from atlasfold.common import protein, residue_constants, templates
from atlasfold.data.fasta import read_fasta
from atlasfold.data.template_input import (
    TemplateInput,
    _alignment_indices,
    _normalize_sequence,
    _parse_structure,
    _read_chain,
)

logger = logging.getLogger("atlasfold.multimer")

_MSA_SEARCH_KWARGS = {
    "F1": 0.1,
    "F2": 0.1,
    "F3": 0.1,
    "E": 100,
    "incE": 100,
    "domE": 100,
    "incdomE": 100,
}
_ENTRY_CACHE_SIZE = 64
_DELETE_DOT_WS = str.maketrans("", "", ". \t\n\r\v\f")
_DELETE_LOWER = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz")
_LOWER_RUN_RE = re.compile(r"[a-z]+")


def load_msa_json(path: Path) -> dict[str, dict[str, Path]]:
    """Resolve one A3M per requested target and chain, relative to the manifest."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of FASTA targets to chains.")
    for name, chains in data.items():
        if not isinstance(chains, dict):
            raise ValueError(f"{name}: expected a mapping of chain IDs to A3M paths.")
        for chain, file in chains.items():
            if not isinstance(file, str) or not file:
                raise ValueError(f"{name} chain {chain}: expected an A3M path.")
            chains[chain] = path.parent / file
    return data


def _profile(path: Path, query: str, alphabet):
    from pyhmmer import easel, plan7

    rows = [s.translate(_DELETE_DOT_WS) for _, s in read_fasta(path)]
    match_rows = [row.translate(_DELETE_LOWER) for row in rows]
    if not rows or _normalize_sequence(match_rows[0]) != query:
        raise ValueError(f"{path}: A3M query does not match the FASTA chain.")
    rows[0] = match_rows[0] = query
    query_len = len(query)
    if any(len(row) != query_len for row in match_rows):
        raise ValueError(f"{path}: expected equal widths after removing A3M inserts.")

    # Track only columns that actually contain lowercase A3M insertions.
    widths = [0] * (query_len + 1)
    row_inserts: dict[int, dict[int, str]] = {}
    for idx, row in enumerate(rows):
        if len(row) == query_len:
            continue
        inserts: dict[int, str] = {}
        inserted = 0
        for match in _LOWER_RUN_RE.finditer(row):
            col = match.start() - inserted
            text = match.group(0)
            length = len(text)
            inserts[col] = text.upper()
            if length > widths[col]:
                widths[col] = length
            inserted += length
        row_inserts[idx] = inserts

    insert_cols = [col for col, width in enumerate(widths) if width]
    if insert_cols:
        slices = []
        gaps = []
        prev = 0
        for col in insert_cols:
            slices.append((prev, col))
            gaps.append("-" * widths[col])
            prev = col
        tail_start = prev

        padded_rows = []
        for idx, match_row in enumerate(match_rows):
            inserts = row_inserts.get(idx)
            parts = []
            if inserts is None:
                for (start, end), gap in zip(slices, gaps, strict=True):
                    if end > start:
                        parts.append(match_row[start:end])
                    parts.append(gap)
            else:
                for col, (start, end), gap in zip(insert_cols, slices, gaps, strict=True):
                    if end > start:
                        parts.append(match_row[start:end])
                    text = inserts.get(col)
                    parts.append(gap if text is None else text.ljust(widths[col], "-"))
            if tail_start < query_len:
                parts.append(match_row[tail_start:])
            padded_rows.append("".join(parts))

        ref_parts = []
        for (start, end), col in zip(slices, insert_cols, strict=True):
            if end > start:
                ref_parts.append("x" * (end - start))
            ref_parts.append("." * widths[col])
        if tail_start < query_len:
            ref_parts.append("x" * (query_len - tail_start))
        reference = "".join(ref_parts)
    else:
        padded_rows = match_rows
        reference = "x" * query_len

    msa = easel.TextMSA(
        name="query",
        sequences=[
            easel.TextSequence(name=str(i), sequence=row)
            for i, row in enumerate(padded_rows)
        ],
    )
    # Query positions are match states; padded insertion columns are insert states.
    msa.reference = reference
    builder = plan7.Builder(alphabet, architecture="hand")
    hmm, _, _ = builder.build_msa(msa.digitize(alphabet), plan7.Background(alphabet))
    return hmm


def _build_msa_hmm_bytes(item: tuple[str, Path]) -> bytes:
    """Build a plan7 HMM profile from an A3M file and return its binary bytes."""
    from pyhmmer import easel

    query, path = item
    hmm = _profile(path, query, easel.Alphabet.amino())
    buf = io.BytesIO()
    hmm.write(buf, binary=True)
    return buf.getvalue()


@contextmanager
def _cache_path(path: Path):
    """Publish only after decompression and validation succeed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        output = Path(tmp) / path.name
        yield output
        output.replace(path)


def _read_block(path: Path) -> gemmi.cif.Block:
    # Reading to EOF verifies the gzip checksum, including for older cache files.
    with gzip.open(path, "rb") as source:
        block = gemmi.cif.read_string(source.read()).sole_block()
    if not block.find_values("_atom_site.id"):
        raise ValueError(f"No atom records in {path.name}.")
    return block


def _fetch_structure(path: Path) -> tuple[gemmi.cif.Block, gemmi.Structure | None]:
    if path.is_file():
        try:
            return _read_block(path), None
        except (OSError, EOFError, zlib.error, RuntimeError, ValueError) as exc:
            logger.warning("Refreshing unreadable %s: %s", path.name, exc)
    with _cache_path(path) as output:
        url = f"https://files.rcsb.org/download/{path.name}"
        with urlopen(url, timeout=60) as response, output.open("wb") as out:
            shutil.copyfileobj(response, out)
        block = _read_block(output)
        # Validate models before publishing so unreadable downloads are never cached.
        return block, _parse_structure(block)


def _aligned_domains(query: str, hits):
    """Apply AlphaFold 3's template length and coverage filters."""
    for hit in hits:
        if not hit.included:
            continue
        domains = sorted(
            (d for d in hit.domains if d.included),
            key=lambda d: getattr(d, "score", 0.0),
            reverse=True,
        )
        for domain in domains:
            aln = domain.alignment
            # Insertions count towards hit length, but not query coverage.
            match = aln.target_sequence.upper().replace("-", "")
            if len(match) < 10:
                continue
            if len(match) / len(query) > 0.95 and match in query:
                continue
            qi, ti = _alignment_indices(aln)
            if len(qi) / len(query) > 0.1:
                yield hit, aln.target_from - 1, match, qi, ti


def _realign(start, match, missing, sequence, qi, ti):
    """Map a SEQRES domain onto a shorter polymer, allowing deletions only."""
    # https://github.com/google-deepmind/alphafold3/blob/main/src/alphafold3/data/template_realign.py
    if missing < 0:
        raise ValueError("mmCIF polymer is longer than SEQRES.")
    best_score = -1
    for offset in range(max(0, start - missing), start + 1):
        remaining = missing - (start - offset)
        mapping = {}
        score = i = 0
        for j in range(offset, min(len(sequence), offset + len(match))):
            if i == len(match):
                break
            # Skip missing residues if the next structure residue can be matched.
            k = match.find(sequence[j], i, i + remaining + 1)
            if k >= 0:
                remaining -= k - i
                i = k
                score += 1
            mapping[start + i] = j
            i += 1
        if score > best_score:
            best_score, best = score, mapping
    pairs = [(q, best[t]) for q, t in zip(qi, ti, strict=True) if t in best]
    return [q for q, _ in pairs], [t for _, t in pairs]


def _has_usable_coordinates(template: protein.Protein, indices: list[int]) -> bool:
    mask = template.atom_mask[indices]
    if templates.compute_backbone_frame_mask(mask).any():
        return True
    types = np.array(
        [residue_constants.restype_orders[template.sequence[i]] for i in indices]
    )
    _, beta_mask = templates.compute_pseudo_beta(
        types, template.coordinates[indices], mask
    )
    return bool(beta_mask.any())


def _filter_hits(
    query: str,
    hits,
    load_entry,
    target_groups: dict[str, list[str]] | None = None,
) -> list[TemplateInput]:
    selected = []
    seen = set()
    seen_hits = set()
    for hit, start, match, qi, ti in _aligned_domains(query, hits):
        if hit.name in seen_hits:
            continue
        candidates = (
            target_groups.get(hit.name, (hit.name,))
            if target_groups is not None
            else (hit.name,)
        )
        for name in candidates:
            entry, _, chain = name.rpartition("_")
            cand_qi, cand_ti = qi, ti
            try:
                result = load_entry(entry)
                if result is None:
                    continue
                path, structure = result
                template = _read_chain(path, chain, structure=structure)
                sequence = template.sequence
                # Equal-length residue code differences do not change polymer indices.
                if len(template) != hit.length and not sequence.startswith(match, start):
                    cand_qi, cand_ti = _realign(
                        start, match, hit.length - len(template), sequence, qi, ti
                    )
                    if len(cand_qi) / len(query) <= 0.1:
                        continue
            except (
                OSError,
                HTTPException,
                EOFError,
                zlib.error,
                ValueError,
                RuntimeError,
            ) as exc:
                logger.warning("Skipping %s: %s", name, exc)
                continue
            if not _has_usable_coordinates(template, cand_ti):
                continue
            # Aligned positions and residues uniquely identify the projected sequence.
            key = tuple((q, sequence[t]) for q, t in zip(cand_qi, cand_ti, strict=True))
            if key in seen:
                continue
            seen.add(key)
            seen_hits.add(hit.name)
            selected.append(
                TemplateInput(path, cand_qi, cand_ti, chain, _warn_mismatch=False)
            )
            logger.debug(
                "Selected %s (%d residues, E=%.2g)", name, len(cand_qi), hit.evalue
            )
            break
        if len(selected) == templates.MAX_TEMPLATES:
            break
    return selected


class TemplateSearch:
    """Reuse a single in-memory SEQRES database across targets."""

    def __init__(
        self,
        *,
        template_dir: str | Path | None = None,
        pdb_seqres: str | Path | None = None,
        root_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        max_template_date: date = date(2021, 9, 30),
        cpus: int = 8,
    ):
        if cpus < 1:
            raise ValueError("Template search requires at least one CPU.")
        self.cpus = cpus
        self.cutoff = max_template_date
        self.root_dir = (
            Path(root_dir) if root_dir else Path.home() / ".cache" / "atlasfold"
        )
        self.cache_dir = cache_dir
        self.seqres = Path(pdb_seqres) if pdb_seqres else None
        self.directory = Path(template_dir) if template_dir else None
        if self.directory is not None:
            if not self.directory.is_dir():
                raise NotADirectoryError(self.directory)
            if (self.directory / "mmcif_files").is_dir():
                self.directory /= "mmcif_files"
        self._targets = None
        self._total_targets = 0
        self._target_groups: dict[str, list[str]] = {}
        self._cache: dict[tuple[str, Path | None], list[TemplateInput]] = {}
        self._entry_cache: OrderedDict[str, tuple[Path, gemmi.Structure]] = OrderedDict()
        self._rejected_entries: set[str] = set()
        self._cache_lock = threading.Lock()
        self._entry_locks: dict[str, threading.Lock] = {}

    def _resolve_seqres(self) -> Path:
        if self.seqres is not None:
            return self.seqres
        path = self.root_dir / "pdb_seqres_2022_09_28.fasta"
        if self.directory is not None and self.directory.name == "mmcif_files":
            local = self.directory.parent / path.name
            if local.is_file():
                return local
        if not path.is_file():
            archive = hf_hub_download(
                repo_id="SeonghwanSeo/atlasfold-m-260725",
                filename=f"{path.name}.gz",
                revision="v1.1.1",
                cache_dir=self.cache_dir,
            )
            with _cache_path(path) as output:
                with gzip.open(archive, "rb") as source, output.open("wb") as out:
                    shutil.copyfileobj(source, out)
        return path

    def search(
        self,
        sequence: str,
        msa: str | Path | None = None,
    ) -> list[TemplateInput]:
        """Search templates for one protein sequence, optionally using an A3M profile."""
        return self.search_batch([(sequence, msa)])[0]

    def search_batch(
        self,
        queries: Sequence[tuple[str, str | Path | None]],
    ) -> list[list[TemplateInput]]:
        """Search templates for multiple (sequence, msa) queries in batch.

        Parameters
        ----------
        queries : Sequence[tuple[str, str | Path | None]]
            Sequence of (sequence, msa) pairs, where msa is an A3M file path or None.

        Returns
        -------
        list[list[TemplateInput]]
            Selected templates for each query in input order.
        """
        keys: list[tuple[str, Path | None]] = []
        pending: dict[tuple[str, Path | None], None] = {}
        for sequence, msa in queries:
            query = _normalize_sequence(sequence)
            if not query:
                raise ValueError("Empty query sequence.")
            path = Path(msa) if msa is not None else None
            key = (query, path)
            keys.append(key)
            if key not in self._cache:
                pending[key] = None
        if not pending:
            return [list(self._cache[key]) for key in keys]

        try:
            from pyhmmer import easel, plan7
        except ImportError as exc:
            raise ImportError("Template search requires 'pyhmmer>=0.12'.") from exc

        alphabet = easel.Alphabet.amino()
        seq_keys = [(query, path) for query, path in pending if path is None]
        msa_keys = [(query, path) for query, path in pending if path is not None]

        msa_hmms = []
        if msa_keys:
            # Build A3M profiles before loading SEQRES so forked workers stay lean
            # and invalid A3M inputs fail fast.
            if self.cpus > 1 and len(msa_keys) > 1:
                workers = min(self.cpus, len(msa_keys))
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    raw_hmms = list(pool.map(_build_msa_hmm_bytes, msa_keys))
                for data in raw_hmms:
                    with plan7.HMMFile(io.BytesIO(data)) as hmm_file:
                        msa_hmms.append(hmm_file.read())
            else:
                msa_hmms = [_profile(path, query, alphabet) for query, path in msa_keys]

        if seq_keys:
            builder = plan7.Builder(alphabet)
            bg = plan7.Background(alphabet)
            # The single-sequence profile used by phmmer.
            seq_hmms = [
                builder.build(
                    easel.TextSequence(name="query", sequence=query).digitize(alphabet),
                    bg,
                )[0]
                for query, _ in seq_keys
            ]
            self._run_batch(seq_keys, seq_hmms, alphabet)

        if msa_keys:
            self._run_batch(msa_keys, msa_hmms, alphabet, **_MSA_SEARCH_KWARGS)

        return [list(self._cache[key]) for key in keys]

    def _run_batch(
        self,
        batch_keys: list[tuple[str, Path | None]],
        hmms,
        alphabet,
        **kwargs,
    ) -> None:
        hits_iter = self._search_hmms(hmms, alphabet, **kwargs)
        if self.cpus > 1 and len(batch_keys) > 1:
            workers = min(self.cpus, len(batch_keys))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    (
                        (query, path),
                        pool.submit(
                            _filter_hits,
                            query,
                            hits,
                            self._get_entry,
                            self._target_groups,
                        ),
                    )
                    for (query, path), hits in zip(batch_keys, hits_iter, strict=True)
                ]
                for key, future in futures:
                    self._cache[key] = future.result()
        else:
            for (query, path), hits in zip(batch_keys, hits_iter, strict=True):
                self._cache[(query, path)] = _filter_hits(
                    query, hits, self._get_entry, self._target_groups
                )

    def _get_entry(self, entry: str) -> tuple[Path, gemmi.Structure] | None:
        with self._cache_lock:
            if entry in self._rejected_entries:
                return None
            if entry in self._entry_cache:
                self._entry_cache.move_to_end(entry)
                return self._entry_cache[entry]
            lock = self._entry_locks.setdefault(entry, threading.Lock())

        with lock:
            with self._cache_lock:
                if entry in self._rejected_entries:
                    return None
                if entry in self._entry_cache:
                    self._entry_cache.move_to_end(entry)
                    return self._entry_cache[entry]
            result = self._load_entry(entry)
            with self._cache_lock:
                if result is None:
                    self._rejected_entries.add(entry)
                else:
                    self._entry_cache[entry] = result
                    self._entry_cache.move_to_end(entry)
                    if len(self._entry_cache) > _ENTRY_CACHE_SIZE:
                        self._entry_cache.popitem(last=False)
                return result

    def _load_targets(self, alphabet):
        from pyhmmer import easel

        if self._targets is None:
            fasta = self._resolve_seqres()
            logger.info("Loading template sequences from %s", fasta)
            with easel.SequenceFile(
                str(fasta), "fasta", digital=True, alphabet=alphabet
            ) as sequences:
                raw = sequences.read_block()
            unique = easel.DigitalSequenceBlock(alphabet)
            by_seq: dict[bytes, str] = {}
            groups: dict[str, list[str]] = {}
            for seq in raw:
                key = bytes(seq.sequence)
                rep = by_seq.get(key)
                if rep is None:
                    by_seq[key] = seq.name
                    groups[seq.name] = [seq.name]
                    unique.append(seq)
                else:
                    groups[rep].append(seq.name)
            self._targets = unique
            self._total_targets = len(raw)
            self._target_groups = groups
            logger.info(
                "Loaded %d unique template sequences (from %d chains)",
                len(unique),
                len(raw),
            )
        return self._targets

    def _search_hmms(self, hmms, alphabet, **kwargs):
        from pyhmmer import hmmsearch

        targets = self._load_targets(alphabet)
        parallel = "queries" if len(hmms) >= self.cpus else "targets"
        return hmmsearch(
            hmms,
            targets,
            cpus=self.cpus,
            parallel=parallel,
            Z=self._total_targets or None,
            **kwargs,
        )

    def _load_entry(self, entry: str) -> tuple[Path, gemmi.Structure] | None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", entry):
            raise ValueError(f"Invalid PDB ID {entry!r}.")
        if self.directory is None:
            path = self.root_dir / "mmcif" / f"{entry.lower()}.cif.gz"
            block, structure = _fetch_structure(path)
        else:
            for suffix in (".cif", ".cif.gz", ".mmcif", ".mmcif.gz"):
                path = self.directory / (entry.lower() + suffix)
                if path.is_file():
                    break
            else:
                return None

            block = gemmi.cif.read(str(path)).sole_block()
            structure = None
        dates = block.find_values("_pdbx_audit_revision_history.revision_date")
        if not dates:
            return None
        released = min(date.fromisoformat(gemmi.cif.as_string(d)) for d in dates)
        if released > self.cutoff:
            return None
        return path, structure if structure is not None else _parse_structure(block)
