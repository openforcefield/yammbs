from collections.abc import Callable, Sequence

import MDAnalysis
import numpy
from openff.toolkit import Molecule


# TODO: Caching might be useful, but needs to account for two molecules having
#       identical (mapped) SMILES but (crucially!) different conformers.
#       If implementing this, make sure to use MAPPED SMILES as a key, which might
#       require defining another function
def from_openff(molecule: Molecule) -> MDAnalysis.Universe:
    return MDAnalysis.Universe(molecule.to_rdkit())


def _measure(
    molecule: Molecule,
    function: Callable,
    atom_indices: Sequence[tuple[int, ...]],
    order: tuple[int, ...],
) -> dict[tuple[int, ...], float]:
    """Evaluate a distance, angle, or dihedral function on all groups of atoms at once."""
    assert molecule.n_conformers == 1, "Need a conformer for coordinate analysis"

    if len(atom_indices) == 0:
        return dict()

    # MDAnalysis stores positions in single precision
    positions = molecule.conformers[0].m_as("angstrom").astype(numpy.float32)
    ordered_indices = numpy.array(atom_indices)[:, order]

    return dict(zip(atom_indices, function(*positions[ordered_indices].swapaxes(0, 1))))


def get_bonds(molecule: Molecule) -> dict[tuple[int, ...], float]:
    atom_indices = [(bond.atom1_index, bond.atom2_index) for bond in molecule.bonds]

    return _measure(molecule, MDAnalysis.lib.distances.calc_bonds, atom_indices, (0, 1))


def get_angles(molecule: Molecule) -> dict[tuple[int, ...], float]:
    atom_indices = [tuple(molecule.atom_index(atom) for atom in angle) for angle in molecule.angles]

    return _measure(molecule, MDAnalysis.lib.distances.calc_angles, atom_indices, (0, 1, 2))


def get_proper_torsions(molecule: Molecule) -> dict[tuple[int, ...], float]:
    atom_indices = [tuple(molecule.atom_index(atom) for atom in proper) for proper in molecule.propers]

    return _measure(molecule, MDAnalysis.lib.distances.calc_dihedrals, atom_indices, (0, 1, 2, 3))


def get_improper_torsions(molecule: Molecule) -> dict[tuple[int, ...], float]:
    # central atom is SECOND
    atom_indices = [tuple(molecule.atom_index(atom) for atom in improper) for improper in molecule.smirnoff_impropers]

    # calc_dihedrals builds planes using i-j-k and j-k-l, and following that definition
    # the central atom must be first (i), but don't re-order when bookkeeping
    return _measure(molecule, MDAnalysis.lib.distances.calc_dihedrals, atom_indices, (1, 0, 2, 3))
