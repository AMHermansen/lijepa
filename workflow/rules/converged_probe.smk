"""Shared `rule converged_probe`: converged linear and MLP probes on a registry run's best pretrain checkpoint."""

# Included after rules/pretrain.smk. The producer defines `activate_venv_cmd` and `config_dir`.
# One report per registry run at `{pretrain_root}/{run}/ssl/seed{seed}/converged_probe.json`,
# shared by every workflow that reads pretraining probe accuracy.

rule converged_probe:
    input:
        str(pretrain_root) + "/{run}/ssl/seed{seed}/confirm.txt",
    output:
        str(pretrain_root) + "/{run}/ssl/seed{seed}/converged_probe.json",
    wildcard_constraints:
        run="|".join(re.escape(name) for name in sorted(pretrain_registry["runs"], key=len, reverse=True)),
        seed=r"\d+",
    resources:
        # The 1M-jet full-batch fits need the 24 GB+ GPU selected by the profile's default constraint.
        runtime=240,
    params:
        activate_venv_cmd=lambda wc: activate_venv_cmd,
        config_flags=lambda wc: run_config_flags(resolve_run(pretrain_registry, wc.run), config_dir),
        linked_defaults_flags=lambda wc: lejepa_linked_defaults_flags(config_dir),
        extra_overrides=lambda wc: run_override_flags(resolve_run(pretrain_registry, wc.run)),
        checkpoint=lambda wc: ssl_ckpt_for(wc.run, wc.seed),
        val_limit_samples=pretrain_settings["val_limit_samples"],
        train_jets=1_000_000,
        seed=lambda wc: wc.seed,
    shell:
        """
        {params.activate_venv_cmd}

        lijepa-fit-converged-probe --checkpoint {params.checkpoint} \
            --output {output} \
            --train-jets {params.train_jets} \
            --val-jets {params.val_limit_samples} \
            {params.config_flags} \
            {params.linked_defaults_flags} \
            {params.extra_overrides} \
            --data.val_limit_samples={params.val_limit_samples} \
            --seed {params.seed}
        """
