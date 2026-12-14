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

logger = logging.getLogger("atlasfold.multimer")


@dataclasses.dataclass(frozen=True)
class TemplateInput:
    """One structure and an explicit, zero-based query-to-polymer mapping."""

    path: str | Path
    query_indices: Sequence[int]
    template_indices: Sequence[int]

    def __post_init__(self) -> None:
        suffixes = (".cif", ".mmcif", ".cif.gz", ".mmcif.gz")
        if not str(self.path).lower().endswith(suffixes):
            raise ValueError("Expected an mmCIF template (.cif or .mmcif).")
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
        if set(hit) != {"path", "query_indices", "template_indices"}:
            raise ValueError("Expected exactly path, query_indices and template_indices.")
        return cls(directory / hit["path"], hit["query_indices"], hit["template_indices"])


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
        if len(hits) > templates.MAX_TEMPLATES:
            raise ValueError(f"{context}: at most {templates.MAX_TEMPLATES} templates.")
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


def _read_chain(path: Path) -> protein.Protein:
    """Read one protein chain with its full polymer sequence from mmCIF."""
    structure = gemmi.make_structure_from_block(gemmi.cif.read(str(path)).sole_block())
    if not structure:
        raise ValueError(f"No models in template {path}.")
    structure.remove_alternative_conformations()
    structure.setup_entities()
    chains = []
    for chain in structure[0]:
        for residues in chain.subchains():
            entity = structure.get_entity_of(residues)
            if entity and entity.polymer_type in (
                gemmi.PolymerType.PeptideL,
                gemmi.PolymerType.PeptideD,
            ):
                chains.append((chain.name, residues, entity))
    if len(chains) != 1:
        raise ValueError(f"Template {path} must contain exactly one protein chain.")

    chain_id, residues, entity = chains[0]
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


def _featurize_hit(
    query: str, spec: TemplateInput, template: protein.Protein, slot: int
) -> dict[str, np.ndarray]:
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
    mismatch, _, count = templates.template_sequence_mismatch_stats(query, template, hit)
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
        for slot, spec in enumerate(inputs.get(chain.name, ())):
            key = Path(spec.path)
            try:
                if key not in cache:
                    cache[key] = _read_chain(key)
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
