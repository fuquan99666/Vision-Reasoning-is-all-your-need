import pytest

from vreason.cli import main
from vreason.config import (
    ConfigError,
    SummaryConfig,
    config_section_names,
    load_experiment_config,
    load_summary_config,
    parse_overrides,
)
from vreason.core.registry import Registry
from vreason.methods import METHOD_MODULES, get_method
from vreason.methods import available as available_methods
from vreason.plugins import ANALYSIS_MODULES, get_analysis
from vreason.plugins import available as available_analyses


def test_parse_overrides_builds_dotted_mapping():
    assert parse_overrides([
        "generation.chunk_size=8", "runtime.smoke=true", "dataset.subset=MathVision",
    ]) == {
        "generation": {"chunk_size": 8},
        "runtime": {"smoke": True},
        "dataset": {"subset": "MathVision"},
    }


def test_parse_overrides_rejects_bad_item():
    with pytest.raises(ConfigError):
        parse_overrides(["nope"])


def test_experiment_config_defaults():
    cfg = load_experiment_config()
    assert cfg.dataset.subset == "MathVista_MINI"
    assert cfg.generation.max_new_tokens == 8192
    assert cfg.generation.probe_max_new_tokens == 512
    assert cfg.attention_floor.tau == 0.05
    assert cfg.attention_probe.mode == "main"
    assert cfg.runtime.shard_count == 1


def test_experiment_config_rejects_unknown_key():
    with pytest.raises(ConfigError, match="unknown option"):
        load_experiment_config(overrides={"generation": {"nope": 1}})


def test_plugin_sections_are_registered_and_typed():
    assert {"protocol", "attention_floor", "reimage"} <= set(config_section_names())
    cfg = load_experiment_config(
        overrides={"protocol": {"stages": [1, 3]}, "reimage": {"max_ok": 2}}
    )
    assert cfg.protocol.stages == (1, 3)
    assert cfg.reimage.max_ok == 2
    assert cfg.sections["protocol"] is cfg.protocol


def test_experiment_config_rejects_unknown_section():
    with pytest.raises(ConfigError, match="unknown option.*mystery"):
        load_experiment_config(overrides={"mystery": {"x": 1}})


def test_experiment_config_rejects_wrong_type():
    with pytest.raises(ConfigError, match="generation.chunk_size"):
        load_experiment_config(overrides={"generation": {"chunk_size": "many"}})


def test_experiment_config_validates_ranges():
    with pytest.raises(ConfigError, match="shard_index"):
        load_experiment_config(
            overrides={"runtime": {"shard_index": 2, "shard_count": 1}}
        )


def test_load_experiment_config_merges_file_and_overrides(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text('{"dataset": {"subset": "MathVision", "max_samples": 5}}',
                 encoding="utf-8")
    cfg = load_experiment_config(p, {"dataset": {"max_samples": 2}})
    assert cfg.dataset.subset == "MathVision"
    assert cfg.dataset.max_samples == 2


def test_summary_config_is_typed():
    cfg = load_summary_config(overrides={"paper": False, "models": ["m"]})
    assert isinstance(cfg, SummaryConfig)
    assert cfg.paper is False
    assert cfg.models == ("m",)


def test_registry_rejects_duplicates_and_reports_names():
    reg = Registry("thing")
    reg.register("x", object())
    with pytest.raises(ValueError):
        reg.register("x", object())
    with pytest.raises(KeyError):
        reg.get("missing")
    assert reg.names() == ["x"]


def test_method_and_analysis_catalogues_are_consistent():
    assert set(available_methods()) == set(METHOD_MODULES)
    assert set(available_analyses()) == set(ANALYSIS_MODULES)


def test_get_method_rejects_unknown_without_importing():
    with pytest.raises(KeyError):
        get_method("does-not-exist")


def test_get_analysis_rejects_unknown():
    with pytest.raises(KeyError):
        get_analysis("does-not-exist")


def test_cli_list_runs(capsys):
    main(["list"])
    out = capsys.readouterr().out
    assert "visualswap" in out
    assert "attention_probe" in out
