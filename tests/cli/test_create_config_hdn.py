from careamics.cli.main import main
from careamics.config.hdn_configuration import HDNConfiguration
from careamics.config.utils.configuration_io import load_configuration


def test_create_hdn_config(tmp_path):
    main(
        [
            "config-hdn",
            "--output_path",
            str(tmp_path),
            "--experiment_name",
            "test-hdn",
            "--data_type",
            "array",
            "--axes",
            "YX",
            "--patch_size",
            "64",
            "64",
            "--batch_size",
            "8",
        ]
    )

    config = load_configuration(tmp_path / "careamics.yaml")
    assert isinstance(config, HDNConfiguration)


def test_create_hdn_config_n_channels(tmp_path):
    main(
        [
            "config-hdn",
            "--output_path",
            str(tmp_path),
            "--experiment_name",
            "test-hdn",
            "--data_type",
            "array",
            "--axes",
            "SCYX",
            "--patch_size",
            "64",
            "64",
            "--batch_size",
            "8",
            "--n_channels",
            "2",
        ]
    )

    config = load_configuration(tmp_path / "careamics.yaml")
    assert isinstance(config, HDNConfiguration)
    assert config.algorithm_config.model.in_channels == 2
    assert config.algorithm_config.model.output_channels == 2
