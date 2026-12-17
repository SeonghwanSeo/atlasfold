"""Search PDB SEQRES for per-chain AtlasFold-M templates."""

from __future__ import annotations

import gzip
import json
import logging
import re
import shutil
import tempfile
import zlib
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

    rows = [re.sub(r"[.\s]", "", s) for _, s in read_fasta(path)]
    match_rows = [re.sub(r"[a-z]", "", row) for row in rows]
    if not rows or _normalize_sequence(match_rows[0]) != query:
        raise ValueError(f"{path}: A3M query does not match the FASTA chain.")
    rows[0] = query
    if any(len(row) != len(query) for row in match_rows):
        raise ValueError(f"{path}: expected equal widths after removing A3M inserts.")

    # Keep insertions, padding each insertion region across the alignment.
    parts = [re.split(r"([^a-z])", row) for row in rows]
    widths = [max(map(len, column)) for column in zip(*parts, strict=True)]
    rows = [
        "".join(
            part.upper().ljust(width, "-")
            for part, width in zip(row, widths, strict=True)
        )
        for row in parts
    ]
    msa = easel.TextMSA(
        name="query",
        sequences=[
            easel.TextSequence(name=str(i), sequence=row) for i, row in enumerate(rows)
        ],
    )
    # Query positions are match states; padded insertion columns are insert states.
    msa.reference = "".join(
        "x" if i % 2 else "." * width for i, width in enumerate(widths)
    )
    builder = plan7.Builder(alphabet, architecture="hand")
    hmm, _, _ = builder.build_msa(msa.digitize(alphabet), plan7.Background(alphabet))
    return hmm


@contextmanager
def _cache_path(path: Path):
    """Publish only after decompression and validation succeed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        output = Path(tmp) / path.name
        yield output
        output.replace(path)


def _read_download(path: Path) -> tuple[gemmi.cif.Block, gemmi.Structure]:
    # Reading to EOF verifies the gzip checksum, including for older cache files.
    with gzip.open(path, "rb") as source:
        block = gemmi.cif.read_string(source.read()).sole_block()
    if not block.find_values("_atom_site.id"):
        raise ValueError(f"No atom records in {path.name}.")
    return block, _parse_structure(block)


def _fetch_structure(path: Path) -> tuple[gemmi.cif.Block, gemmi.Structure]:
    if path.is_file():
        try:
            return _read_download(path)
        except (OSError, EOFError, zlib.error, RuntimeError, ValueError) as exc:
            logger.warning("Refreshing unreadable %s: %s", path.name, exc)
    with _cache_path(path) as output:
        url = f"https://files.rcsb.org/download/{path.name}"
        with urlopen(url, timeout=60) as response, output.open("wb") as out:
            shutil.copyfileobj(response, out)
        return _read_download(output)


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
        self._last_entry: tuple[str, tuple[Path, gemmi.Structure] | None] | None = None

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
        query = _normalize_sequence(sequence)
        if not query:
            raise ValueError("Empty query sequence.")
        path = Path(msa) if msa is not None else None
        key = (query, path)
        if key not in self._cache:
            hits = (
                self._search_sequence(query)
                if path is None
                else self._search_msa(query, path)
            )
            self._cache[key] = _filter_hits(
                query, hits, self._get_entry, self._target_groups
            )
        return list(self._cache[key])

    def _get_entry(self, entry: str) -> tuple[Path, gemmi.Structure] | None:
        # Consecutive hits often refer to different chains of the same PDB entry.
        if self._last_entry is None or self._last_entry[0] != entry:
            self._last_entry = (entry, self._load_entry(entry))
        return self._last_entry[1]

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

    def _search_hmm(self, hmm, alphabet, **kwargs):
        from pyhmmer import hmmsearch

        targets = self._load_targets(alphabet)
        (hits,) = hmmsearch(
            hmm,
            targets,
            cpus=self.cpus,
            parallel="targets",
            Z=self._total_targets or None,
            **kwargs,
        )
        return hits

    def _search_sequence(self, query: str):
        try:
            from pyhmmer import easel, plan7
        except ImportError as exc:
            raise ImportError("Template search requires 'pyhmmer>=0.12'.") from exc

        alphabet = easel.Alphabet.amino()
        # The single-sequence profile used by phmmer.
        sequence = easel.TextSequence(name="query", sequence=query).digitize(alphabet)
        hmm, _, _ = plan7.Builder(alphabet).build(sequence, plan7.Background(alphabet))
        return self._search_hmm(hmm, alphabet)

    def _search_msa(self, query: str, msa: Path):
        try:
            from pyhmmer import easel
        except ImportError as exc:
            raise ImportError("Template search requires 'pyhmmer>=0.12'.") from exc

        alphabet = easel.Alphabet.amino()
        hmm = _profile(msa, query, alphabet)
        return self._search_hmm(
            hmm,
            alphabet,
            F1=0.1,
            F2=0.1,
            F3=0.1,
            E=100,
            incE=100,
            domE=100,
            incdomE=100,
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
