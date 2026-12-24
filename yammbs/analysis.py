"""Analysis routines for optimizations."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy
from openff.toolkit import Molecule, Quantity
from openff.toolkit.utils import LicenseError

from yammbs._base.array import Array
from yammbs._base.base import ImmutableModel

if TYPE_CHECKING:
    from pandas import DataFrame


class DDE(ImmutableModel):
    """A model containing relative energy differences (DDEs) of a molecule."""

    qcarchive_id: int
    difference: float | None


class DDECollection(list[DDE]):
    """A model containing DDEs of a dataset of molecules."""

    def to_dataframe(self) -> "DataFrame":
        """Convert the collection to a pandas DataFrame."""
        import pandas

        return pandas.DataFrame(
            [dde.difference for dde in self],
            index=pandas.Index([dde.qcarchive_id for dde in self]),
            columns=["difference"],
        )

    def to_csv(self, path: str):
        """Write the collection to a CSV file."""
        self.to_dataframe().to_csv(path)


class RMSD(ImmutableModel):
    """A model containing the root-mean-square deviations of conformers a molecule."""

    qcarchive_id: int
    rmsd: float


class RMSDCollection(list[RMSD]):
    """A model containing RMSDs of a dataset of molecules."""

    def to_dataframe(self) -> "DataFrame":
        """Convert the collection to a pandas DataFrame."""
        import pandas

        return pandas.DataFrame(
            [rmsd.rmsd for rmsd in self],
            index=pandas.Index([rmsd.qcarchive_id for rmsd in self]),
            columns=["rmsd"],
        )

    def to_csv(self, path: str):
        """Write the collection to a CSV file."""
        self.to_dataframe().to_csv(path)


class ICRMSD(ImmutableModel):
    """A model containing the internal coordinate RMSDs of a molecule."""

    qcarchive_id: int
    icrmsd: dict[str, float]


class ICRMSDCollection(list):
    """A model containing internal coordinate RMSDs of a dataset of molecules."""

    def to_dataframe(self) -> "DataFrame":
        """Convert the collection to a pandas DataFrame."""
        import pandas

        return pandas.DataFrame(
            [
                (
                    icrmsd.icrmsd["Bond"],
                    icrmsd.icrmsd["Angle"],
                    icrmsd.icrmsd.get("Dihedral", pandas.NA),
                    icrmsd.icrmsd.get("Improper", pandas.NA),
                )
                for icrmsd in self
            ],
            index=pandas.Index([rmsd.qcarchive_id for rmsd in self]),
            columns=["Bond", "Angle", "Dihedral", "Improper"],
        )

    def to_csv(self, path: str):
        """Write the collection to a CSV file."""
        self.to_dataframe().to_csv(path)


class TFD(ImmutableModel):
    """A model containing the TFD of a molecule."""

    qcarchive_id: int
    tfd: float


class TFDCollection(list):
    """A model containing TFDs of a collection of molecules."""

    def to_dataframe(self) -> "DataFrame":
        """Convert the collection to a pandas DataFrame."""
        import pandas

        return pandas.DataFrame(
            [tfd.tfd for tfd in self],
            index=pandas.Index([tfd.qcarchive_id for tfd in self]),
            columns=["tfd"],
        )

    def to_csv(self, path: str):
        """Write the collection to a CSV file."""
        self.to_dataframe().to_csv(path)


def _copy_with_conformer(molecule: Molecule, conformer: Array) -> Molecule:
    """Copy a molecule, replacing any conformers it has with the given one."""
    molecule = Molecule(molecule)
    molecule.clear_conformers()
    molecule.add_conformer(Quantity(conformer, "angstrom"))

    return molecule


def get_rmsd(
    molecule: Molecule,
    reference: Array,
    target: Array,
) -> float:
    """Compute the RMSD between two sets of coordinates."""
    return get_rmsds(molecule, [reference], [target])[0]


def get_rmsds(
    molecule: Molecule,
    references: Sequence[Array],
    targets: Sequence[Array],
) -> list[float]:
    """Compute the RMSD between each pair of reference and target coordinates of one molecule.

    The molecule is only converted to an OpenEye or RDKit molecule once, so this is faster than calling `get_rmsd` on
    each pair.
    """
    try:
        return _get_rmsds_openeye_arrays(molecule, references, targets)
    except (ImportError, LicenseError):
        return _get_rmsds_rdkit_arrays(molecule, references, targets)


def _get_rmsd_openeye(
    molecule1: Molecule,
    molecule2: Molecule,
) -> float:
    """Compute the RMSD between two molecules with OpenEye."""
    return _get_rmsds_openeye_arrays(molecule1, molecule1.conformers, molecule2.conformers)[0]


def _get_rmsds_openeye_arrays(
    molecule: Molecule,
    references: Sequence[Array],
    targets: Sequence[Array],
) -> list[float]:
    """Compute the RMSD between pairs of coordinates with OpenEye."""
    from openeye import oechem

    reference_molecule = _copy_with_conformer(molecule, references[0]).to_openeye()
    target_molecule = oechem.OEMol(reference_molecule)

    rmsds = list()

    for reference, target in zip(references, targets):
        reference_molecule.SetCoords(oechem.OEFloatArray(Quantity(reference, "angstrom").m.flatten()))
        target_molecule.SetCoords(oechem.OEFloatArray(Quantity(target, "angstrom").m.flatten()))

        # oechem appears to not support named arguments, but it's hard to tell
        # since the Python API is not documented
        rmsds.append(oechem.OERMSD(reference_molecule, target_molecule, True, True, True))

    return rmsds


def _get_rmsd_rdkit(
    molecule1: Molecule,
    molecule2: Molecule,
) -> float:
    """Compute the RMSD between two molecules with RDKit."""
    return _get_rmsds_rdkit_arrays(molecule1, molecule1.conformers, molecule2.conformers)[0]


def _get_rmsds_rdkit_arrays(
    molecule: Molecule,
    references: Sequence[Array],
    targets: Sequence[Array],
) -> list[float]:
    """Compute the RMSD between pairs of coordinates with RDKit."""
    from rdkit.Chem import Mol
    from rdkit.Chem.rdMolAlign import GetBestRMS
    from rdkit.Chem.rdmolops import RemoveHs

    rdmol = _copy_with_conformer(molecule, references[0]).to_rdkit()

    def _without_hydrogens(coordinates: Array) -> Mol:
        rdmol.GetConformer().SetPositions(Quantity(coordinates, "angstrom").m)

        return RemoveHs(rdmol, updateExplicitCount=True)

    return [
        GetBestRMS(_without_hydrogens(reference), _without_hydrogens(target))
        for reference, target in zip(references, targets)
    ]


def get_internal_coordinates(
    molecule: Molecule,
    reference: Array,
    target: Array,
    _types: tuple[str, ...] = ("Bond", "Angle", "Dihedral", "Improper"),
) -> dict[str, dict[tuple[int, ...], tuple[float, float]]]:
    """Get internal coordinates of two conformers of the same molecule using MDAnalysis.

    The return value is keyed by valence type (Bond, Angle, Dihedral, Improper). Each
    value is itself a dictionary containing key-val pairs of relevant atom indices and a
    2-length tuple of the internal coordinates. The first tuple is the internal coordinate
    of the reference conformer, the second is the internal coordinate of the target.

    The conformers attached to the `molecule` argument are ignored, only the values in
    the `reference` and `target` arguments are used. The `molecule` argument is only used
    to determine the atom indices of the internal coordinates.

    Parameters
    ----------
    molecule : openff.toolkit.Molecule
        The molecule to get the internal coordinates for.
    reference : numpy.ndarray or openff.toolkit.Quantity
        The "reference" conformer to get the internal coordinates for. If unitless,
        assumed to be in Angstroms.
    target : numpy.ndarray or openff.toolkit.Quantity
        The "target" conformer to get the internal coordinates for. If unitless, assumed
        to be in Angstroms.

    Returns
    -------
    dict[str, dict[tuple[int, ...], tuple[int, int]]]
        A dictionary of dictionaries containing the internal coordinates of the two
        conformers. The keys of the outer dictionary are the valence types (Bond, Angle,
        Dihedral, Improper). The keys of the inner dictionaries are tuples of atom
        indices. The values of the inner dictionaries are tuples of the internal
        coordinates, the first value corresponding to the "reference" conformer and the
        second to the "target" conformer.

    """
    from yammbs._mdanalysis import get_angles, get_bonds, get_improper_torsions, get_proper_torsions

    reference_molecule = Molecule(molecule)
    target_molecule = Molecule(molecule)

    reference_molecule.clear_conformers()
    target_molecule.clear_conformers()

    reference_molecule.add_conformer(Quantity(reference, "angstrom"))
    target_molecule.add_conformer(Quantity(target, "angstrom"))

    internal_coordinates: dict[str, dict[tuple[int, ...], tuple[float, float]]] = dict()

    key_func_mapping = {
        "Bond": get_bonds,
        "Angle": get_angles,
        "Dihedral": get_proper_torsions,
        "Improper": get_improper_torsions,
    }

    for _type in _types:
        try:
            reference_values: dict = key_func_mapping[_type](reference_molecule)  # type: ignore[assignment]
            target_values: dict = key_func_mapping[_type](target_molecule)  # type: ignore[assignment]

            assert reference_values.keys() == target_values.keys()

            internal_coordinates[_type] = dict()

            for key in reference_values:
                internal_coordinates[_type][key] = (
                    reference_values[key],
                    target_values[key],
                )

        except KeyError:
            raise ValueError(f"Unknown internal coordinate type: {_type}")

    return internal_coordinates


def get_internal_coordinate_differences(
    molecule: Molecule,
    reference: Array,
    target: Array,
    _types: tuple[str, ...] = ("Bond", "Angle", "Dihedral", "Improper"),
) -> dict[str, dict[tuple[int, ...], float]]:
    """Get internal coordinate differences between two conformers of one molecule.

    The behavior is identical to get_internal_coordinates, except that the return value
    is the difference in the relevant internal coordinate of each conformers, not the
    two values themselves.

    The conformers attached to the `molecule` argument are ignored, only the values in
    the `reference` and `target` arguments are used. The `molecule` argument is only used
    to determine the atom indices of the internal coordinates.

    Parameters
    ----------
    molecule : openff.toolkit.Molecule
        The molecule to get the internal coordinates for.
    reference : numpy.ndarray or openff.toolkit.Quantity
        The "reference" conformer to get the internal coordinates for. If unitless,
        assumed to be in Angstroms.
    target : numpy.ndarray or openff.toolkit.Quantity
        The "target" conformer to get the internal coordinates for. If unitless, assumed
        to be in Angstroms.

    Returns
    -------
    dict[str, dict[tuple[int, ...], float]]
        A dictionary of dictionaries containing the internal coordinates of the two
        conformers. The keys of the outer dictionary are the valence types (Bond, Angle,
        Dihedral, Improper). The keys of the inner dictionaries are tuples of atom
        indices. The values of the inner dictionaries are differences of the internal
        coordinates between the "target" and "reference" conformer.

    """
    differences: dict[str, dict[tuple[int, ...], float]] = dict()

    internal_coordinates = get_internal_coordinates(
        molecule=molecule,
        reference=reference,
        target=target,
        _types=_types,
    )

    for label, values_with_indices in internal_coordinates.items():
        differences[label] = dict()

        for indices, values in values_with_indices.items():
            differences[label][indices] = values[1] - values[0]

    return differences


def get_internal_coordinate_rmsds(
    molecule: Molecule,
    reference: Array,
    target: Array,
    _types: tuple[str, ...] = ("Bond", "Angle", "Dihedral", "Improper"),
) -> dict[str, float]:
    """Get internal coordinate RMSDs between two conformers of one molecule.

    The behavior is identical to get_internal_coordinates, except that the return value
    is the RMSD of all internal coordinate differences of a particular type.

    The conformers attached to the `molecule` argument are ignored, only the values in
    the `reference` and `target` arguments are used. The `molecule` argument is only
    used to determine the atom indices of the internal coordinates.

    Parameters
    ----------
    molecule : openff.toolkit.Molecule
        The molecule to get the internal coordinates for.
    reference : numpy.ndarray or openff.toolkit.Quantity
        The "reference" conformer to get the internal coordinates for. If unitless,
        assumed to be in Angstroms.
    target : numpy.ndarray or openff.toolkit.Quantity
        The "target" conformer to get the internal coordinates for. If unitless, assumed
        to be in Angstroms.

    Returns
    -------
    dict[str, float]
        A dictionary containing the internal coordinate RMSDs between the two
        conformers, averaged over all internal coordinates of a given type, keyed by
        the name of that type.

    """
    from yammbs._forcebalance import compute_rmsd as forcebalance_rmsd

    internal_coordinates = get_internal_coordinates(
        molecule=molecule,
        reference=reference,
        target=target,
        _types=_types,
    )

    internal_coordinate_rmsd = dict()

    for _type, values_with_indices in internal_coordinates.items():
        if len(values_with_indices) == 0:
            continue

        _qm_values = [value[0] for value in values_with_indices.values()]
        _mm_values = [value[1] for value in values_with_indices.values()]

        qm_values = numpy.array(_qm_values)
        mm_values = numpy.array(_mm_values)

        # Converting from radians to degrees
        if _type in ["Angle", "Dihedral", "Improper"]:
            rmsd = forcebalance_rmsd(
                qm_values * 180 / numpy.pi,
                mm_values * 180 / numpy.pi,
                360,
            )
        else:
            rmsd = forcebalance_rmsd(qm_values, mm_values)

        internal_coordinate_rmsd[_type] = rmsd

    return internal_coordinate_rmsd


def get_tfd(
    molecule: Molecule,
    reference: Array,
    target: Array,
) -> float:
    """Get the torsion fingerprint deviation between two conformers of one molecule."""
    return get_tfds(molecule, [reference], [target])[0]


def get_tfds(
    molecule: Molecule,
    references: Sequence[Array],
    targets: Sequence[Array],
) -> list[float]:
    """Get the torsion fingerprint deviation between each pair of reference and target conformers of one molecule.

    The RDKit molecule, torsions, and torsion weights only depend on the molecular graph, so they are only computed
    once. This is otherwise equivalent to calling `TorsionFingerprints.GetTFDBetweenMolecules` on each pair.
    """
    from rdkit.Chem import TorsionFingerprints

    rdmol = _copy_with_conformer(molecule, references[0]).to_rdkit()
    torsions, ring_torsions = TorsionFingerprints.CalculateTorsionLists(rdmol)
    weights = TorsionFingerprints.CalculateTorsionWeights(rdmol)

    def _torsion_angles(coordinates: Array) -> list:
        rdmol.GetConformer().SetPositions(Quantity(coordinates, "angstrom").m)

        return TorsionFingerprints.CalculateTorsionAngles(rdmol, torsions, ring_torsions)

    return [
        TorsionFingerprints.CalculateTFD(_torsion_angles(reference), _torsion_angles(target), weights=weights)
        for reference, target in zip(references, targets)
    ]
