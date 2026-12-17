"""Local, per-chain structure templates for AtlasFold-M inference."""

from __future__ import annotations

import dataclasses
import json
import logging
import warnings
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import TypeAlias

import gemmi
import numpy as np

from atlasfold.common import protein, residue_constants, templates

logger = logging.getLogger("atlasfold.template")


@dataclasses.dataclass(frozen=True)
class TemplateInput:
    """One structure with an optional zero-based query-to-polymer mapping."""

    path: str | Path
    query_indices: Sequence[int] | None = None
    template_indices: Sequence[int] | None = None
    # Author chain ID in a multi-chain mmCIF entry.
    chain_id: str | None = None
    _warn_mismatch: bool = dataclasses.field(
        default=True, repr=False, compare=False, kw_only=True
    )

    def __post_init__(self) -> None:
        suffixes = (".cif", ".mmcif", ".cif.gz", ".mmcif.gz")
        if not str(self.path).lower().endswith(suffixes):
            raise ValueError("Expected an mmCIF template (.cif or .mmcif).")
        if self.chain_id is not None and (
            not isinstance(self.chain_id, str) or not self.chain_id.strip()
        ):
            raise ValueError("Expected a nonempty template chain_id.")
        if self.query_indices is None and self.template_indices is None:
            return
        if self.query_indices is None or self.template_indices is None:
            raise ValueError("Supply query_indices and template_indices together.")
        if len(self.query_indices) != len(self.template_indices):
            raise ValueError("Query and template index lists must have equal length.")
        for indices in (self.query_indices, self.template_indices):
            if not len(indices) or not all(
                type(i) is int or isinstance(i, np.integer) for i in indices
            ):
                raise ValueError("Expected a nonempty list of integer positions.")
            if indices[0] < 0 or any(i >= j for i, j in pairwise(indices)):
                raise ValueError("Positions must be zero-based and strictly increasing.")

    @classmethod
    def from_json(cls, hit: dict, directory: Path) -> TemplateInput:
        """Resolve one mmCIF path relative to the JSON manifest."""
        if not isinstance(hit, dict) or "path" not in hit:
            raise ValueError("Expected an mmCIF path.")
        allowed = {"path", "query_indices", "template_indices", "chain_id"}
        if unknown := set(hit) - allowed:
            raise TypeError(f"Unexpected template fields: {sorted(unknown)}")
        fields = hit.copy()
        fields["path"] = directory / hit["path"]
        return cls(**fields)


ChainTemplates: TypeAlias = Mapping[str, Sequence[TemplateInput]]


def validate_templates(name: str, num_chains: int, inputs: ChainTemplates) -> None:
    """Reject invalid chain assignments before batching or starting GPU workers."""
    chain_ids = protein._default_chain_ids(num_chains)
    for chain, hits in inputs.items():
        context = f"{name} chain {chain}"
        if chain not in chain_ids:
            raise ValueError(
                f"{context}: unknown query chain. Expected one of {chain_ids}."
            )
        for hit in hits:
            if not Path(hit.path).is_file():
                raise FileNotFoundError(f"{context}: missing template file {hit.path}.")


def load_template_json(path: Path) -> dict[str, ChainTemplates]:
    """Read target -> query chain -> hits, resolving paths beside the JSON file."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} must map FASTA target names to chain templates.")
    targets = {}
    for name, chains in data.items():
        if not isinstance(chains, dict):
            raise ValueError(f"{name}: expected a mapping of query chains to templates.")
        targets[name] = {}
        for chain, hits in chains.items():
            try:
                targets[name][chain] = [
                    TemplateInput.from_json(hit, path.parent) for hit in hits
                ]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} chain {chain}: {exc}") from exc
    return targets


def _parse_structure(block: gemmi.cif.Block) -> gemmi.Structure:
    structure = gemmi.make_structure_from_block(block)
    if not structure:
        raise ValueError("No models in template.")
    structure.remove_alternative_conformations()
    structure.setup_entities()
    return structure


def _read_chain(
    path: Path, chain_id: str | None = None, *, structure: gemmi.Structure | None = None
) -> protein.Protein:
    """Select one protein by its author chain ID in the first model."""
    if structure is None:
        structure = _parse_structure(gemmi.cif.read(str(path)).sole_block())
    chains = []
    for chain in structure[0]:
        if chain_id is not None and chain.name != chain_id:
            continue
        for residues in chain.subchains():
            entity = structure.get_entity_of(residues)
            if entity and entity.polymer_type in (
                gemmi.PolymerType.PeptideL,
                gemmi.PolymerType.PeptideD,
            ):
                chains.append((chain.name, residues, entity))
    if not chains:
        raise ValueError(f"No matching protein chain in {path} (chain_id={chain_id!r}).")
    if len(chains) != 1:
        raise ValueError(
            f"Expected exactly one protein chain in {path}. "
            "Specify the template author chain_id."
        )
    return _chain_to_protein(path, *chains[0])


def _chain_to_protein(
    path: Path, chain_id: str, residues: gemmi.ResidueSpan, entity: gemmi.Entity
) -> protein.Protein:
    """Keep the full polymer sequence, including unresolved positions."""
    if not entity.full_sequence:
        raise ValueError("Missing mmCIF polymer sequence (_entity_poly_seq).")
    sequence = residue_constants.convert_full_sequence_to_sequence(
        [gemmi.Entity.first_mon(name) for name in entity.full_sequence],
        standardize_ambiguous=True,
    )
    # Leave unresolved positions as NaN so Protein.atom_mask excludes them.
    result = protein.Protein.get_empty(path.stem, sequence, chain_id=chain_id)
    for res in residues:
        if res.label_seq is None or not 1 <= res.label_seq <= len(sequence):
            raise ValueError(f"Invalid label_seq_id in {path}.")
        i = res.label_seq - 1
        restype = residue_constants.restype_1to3[sequence[i]]
        atom_order = residue_constants.restype_atom14_order[restype]
        for atom in res:
            atom_i = atom_order.get(atom.name.strip().upper())
            if atom_i is not None and atom.occ > 0:
                result.coordinates[i, atom_i] = atom.pos.tolist()
    return result


def _alignment_indices(alignment) -> tuple[list[int], list[int]]:
    """Walk a local HMMER alignment, accounting for both insertions and deletions."""
    q = alignment.hmm_from - 1
    t = alignment.target_from - 1
    query_indices, template_indices = [], []
    for model, target in zip(
        alignment.hmm_sequence, alignment.target_sequence, strict=True
    ):
        if model != "." and target != "-":
            query_indices.append(q)
            template_indices.append(t)
        q += model != "."
        t += target != "-"
    return query_indices, template_indices


def align_template(query: str, target: str) -> tuple[list[int], list[int]]:
    """Align one supplied polymer locally without searching the PDB database."""
    # A unique exact match also covers short peptides below phmmer's thresholds.
    for longer, shorter in ((query, target), (target, query)):
        start = longer.find(shorter)
        if start >= 0 and start == longer.rfind(shorter):
            positions = list(range(len(shorter)))
            offset = list(range(start, start + len(shorter)))
            return (offset, positions) if longer == query else (positions, offset)

    try:
        from pyhmmer import easel, plan7
    except ImportError as exc:
        raise ImportError(
            "Install 'pyhmmer>=0.12' to align templates or supply both index lists."
        ) from exc

    alphabet = easel.Alphabet.amino()
    q = easel.TextSequence(name="query", sequence=query).digitize(alphabet)
    t = easel.TextSequence(name="template", sequence=target).digitize(alphabet)
    hits = plan7.Pipeline(alphabet).search_seq(
        q, easel.DigitalSequenceBlock(alphabet, [t])
    )
    if (
        not hits
        or not hits[0].included
        or hits[0].best_domain is None
        or not hits[0].best_domain.included
    ):
        raise ValueError(
            "No significant phmmer alignment. Check the chain or supply "
            "query_indices and template_indices explicitly."
        )
    return _alignment_indices(hits[0].best_domain.alignment)


def _normalize_sequence(sequence: str) -> str:
    sequence = "".join(sequence.split()).upper()
    return "".join(
        aa if aa in residue_constants.restype_orders else "X" for aa in sequence
    )


def resolve_templates(
    name: str,
    chains: Sequence[str],
    inputs: ChainTemplates,
) -> dict[str, list[TemplateInput]]:
    """Validate and align any templates missing explicit residue indices."""
    validate_templates(name, len(chains), inputs)
    sequences = {
        chain: _normalize_sequence(seq)
        for chain, seq in zip(
            protein._default_chain_ids(len(chains)), chains, strict=True
        )
    }
    cache: dict[tuple[Path, str | None], protein.Protein] = {}
    resolved: dict[str, list[TemplateInput]] = {}
    for chain, hits in inputs.items():
        if len(hits) > templates.MAX_TEMPLATES:
            logger.warning(
                "%s chain %s: using first %d of %d templates.",
                name,
                chain,
                templates.MAX_TEMPLATES,
                len(hits),
            )
        chain_hits: list[TemplateInput] = []
        for slot, spec in enumerate(hits[: templates.MAX_TEMPLATES]):
            if spec.query_indices is None:
                key = (Path(spec.path), spec.chain_id)
                try:
                    if key not in cache:
                        cache[key] = _read_chain(*key)
                    qi, ti = align_template(sequences[chain], cache[key].sequence)
                    spec = dataclasses.replace(
                        spec,
                        query_indices=qi,
                        template_indices=ti,
                        _warn_mismatch=False,
                    )
                except (ValueError, RuntimeError) as exc:
                    raise ValueError(
                        f"{name} chain {chain}, template {slot + 1} ({spec.path}): {exc}"
                    ) from exc
            chain_hits.append(spec)
        resolved[chain] = chain_hits
    return resolved


def _featurize_hit(
    query: str, spec: TemplateInput, template: protein.Protein, slot: int
) -> dict[str, np.ndarray]:
    if spec.query_indices is None or spec.template_indices is None:
        raise ValueError(
            "Template alignment indices are missing; call resolve_templates() first."
        )
    # Only the existing training featurizer uses 1-based indices.
    if spec.query_indices[-1] >= len(query) or spec.template_indices[-1] >= len(template):
        raise ValueError(
            f"Alignment outside query [0, {len(query)}) or template [0, {len(template)})."
        )
    hit = templates.TemplateHit(
        str(spec.path),
        slot,
        np.asarray(spec.query_indices, dtype=np.int64) + 1,
        np.asarray(spec.template_indices, dtype=np.int64) + 1,
    )
    if spec._warn_mismatch:
        mismatch, _, count = templates.template_sequence_mismatch_stats(
            query, template, hit
        )
        if mismatch >= 0.5:
            warnings.warn(
                f"{hit.template_id}: {mismatch:.1%} of {count} aligned residues differ "
                "from the query. Check the chain and alignment.",
                stacklevel=3,
            )
    features = templates.featurize_aligned_template(template, hit, len(query))
    if not (
        features["template.pseudo_beta_mask"].any()
        or features["template.backbone_frame_mask"].any()
    ):
        raise ValueError(
            f"No usable aligned backbone or pseudo-beta in {hit.template_id}."
        )
    return features


def featurize_templates(
    complex_input: protein.ProteinMultimer,
    inputs: ChainTemplates,
    num_templates: int,
    bucket_length: int,
) -> dict[str, np.ndarray]:
    """Pack each chain independently, then concatenate and pad on the residue axis."""
    chain_features = []
    cache = {}
    for chain in complex_input.chains:
        hits = []
        for slot, spec in enumerate(inputs.get(chain.name, ())[:num_templates]):
            key = (Path(spec.path), spec.chain_id)
            try:
                if key not in cache:
                    cache[key] = _read_chain(*key)
                template = cache[key]
                hit = _featurize_hit(chain.sequence, spec, template, slot)
            except (ValueError, RuntimeError) as exc:
                raise ValueError(
                    f"{complex_input.name} chain {chain.name}, template {slot + 1} "
                    f"({spec.path}): {exc}"
                ) from exc
            logger.info(
                "%s chain %s, template %s: %d mapped residues",
                complex_input.name,
                chain.name,
                spec.path,
                len(spec.query_indices),
            )
            hits.append(hit)
        chain_features.append(
            templates.pack_template_features(
                hits, num_templates=num_templates, query_length=len(chain)
            )
        )
    return templates.pad_template_features(
        templates.concat_chain_template_features(chain_features), bucket_length
    )
