"""Tests for internal helpers in pdex.__init__."""

import numpy as np
import pandas as pd
import pytest

from pdex import (
    _build_group_gene_map,
    _identify_reference_index,
    _unique_groups,
    _validate_groupby,
)


class TestValidateGroupby:
    def test_valid_column(self):
        obs = pd.DataFrame({"guide": ["A", "B"], "batch": [1, 2]})
        _validate_groupby(obs, "guide")  # should not raise

    def test_missing_column(self):
        obs = pd.DataFrame({"guide": ["A", "B"]})
        with pytest.raises(ValueError, match="Missing column.*nonexistent"):
            _validate_groupby(obs, "nonexistent")

    def test_error_lists_available_columns(self):
        obs = pd.DataFrame({"guide": ["A"], "batch": [1]})
        with pytest.raises(ValueError, match="guide"):
            _validate_groupby(obs, "missing")


class TestIdentifyReferenceIndex:
    def test_found(self):
        groups = np.array(["A", "non-targeting", "B"])
        assert _identify_reference_index(groups, "non-targeting") == 1

    def test_missing(self):
        groups = np.array(["A", "B", "C"])
        with pytest.raises(ValueError, match="Missing reference"):
            _identify_reference_index(groups, "non-targeting")

    def test_duplicate(self):
        groups = np.array(["A", "non-targeting", "non-targeting"])
        with pytest.raises(ValueError, match="Multiple references"):
            _identify_reference_index(groups, "non-targeting")


class TestUniqueGroups:
    def test_basic(self):
        obs = pd.DataFrame({"guide": ["A", "B", "A", "B", "C"]})
        groups, indices = _unique_groups(obs, "guide")
        assert set(groups) == {"A", "B", "C"}
        assert len(indices) == 5

    def test_filters_empty_string(self):
        obs = pd.DataFrame({"guide": ["A", "", "B", ""]})
        groups, indices = _unique_groups(obs, "guide")
        assert "" not in groups
        # Filtered cells get -1 sentinel
        assert len(indices) == 4
        assert (indices[[1, 3]] == -1).all()

    def test_filters_nan(self):
        obs = pd.DataFrame({"guide": ["A", None, "B", None]})
        groups, indices = _unique_groups(obs, "guide")
        assert len(groups) == 2
        assert set(groups) == {"A", "B"}
        # Length preserved, NaN cells get -1
        assert len(indices) == 4
        assert (indices[[1, 3]] == -1).all()


class TestBuildGroupGeneMap:
    VAR_NAMES = pd.Index(["gene_0", "gene_1", "gene_2"])

    @staticmethod
    def _obs(genes, categorical=False):
        obs = pd.DataFrame(
            {"guide": ["non-targeting", "A", "A", "B"], "target_gene": genes}
        )
        if categorical:
            obs["target_gene"] = obs["target_gene"].astype("category")
        return obs

    def test_basic(self):
        obs = self._obs(["non-targeting", "gene_1", "gene_1", "gene_2"])
        result = _build_group_gene_map(
            obs, "guide", "target_gene", "non-targeting", self.VAR_NAMES
        )
        assert result == {"A": 1, "B": 2}
        assert all(isinstance(idx, int) for idx in result.values())

    def test_categorical_with_control_category(self):
        """The control label stays behind as a category that is not a gene.

        Indices must still be integers: a float index cannot slice ``adata.X``.
        """
        obs = self._obs(
            ["non-targeting", "gene_1", "gene_1", "gene_2"], categorical=True
        )
        result = _build_group_gene_map(
            obs, "guide", "target_gene", "non-targeting", self.VAR_NAMES
        )
        assert result == {"A": 1, "B": 2}
        assert all(isinstance(idx, int) for idx in result.values())

    def test_categorical_with_missing_gene_category(self):
        """A skipped gene stays behind as a category; the rest map to integers."""
        obs = self._obs(
            ["gene_0", "not_a_real_gene", "not_a_real_gene", "gene_2"],
            categorical=True,
        )
        with pytest.warns(UserWarning, match="not_a_real_gene"):
            result = _build_group_gene_map(
                obs, "guide", "target_gene", "non-targeting", self.VAR_NAMES
            )
        assert result == {"B": 2}
        assert all(isinstance(idx, int) for idx in result.values())
