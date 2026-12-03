"""Comparison plot rule for the linsep comparison."""

# Included after the entry defines the plot output paths and probe_files.

rule plot_linsep_comparison:
    input:
        probe_files,
    output:
        complete=plot_output_path,
        primary=primary_plot_output_path,
        complete_publication=plot_output_path_publication,
        primary_publication=primary_plot_output_path_publication,
        families=family_plot_output_paths,
        pdfs=[
            str(Path(path).with_suffix(".pdf"))
            for path in [
                plot_output_path,
                primary_plot_output_path,
                plot_output_path_publication,
                primary_plot_output_path_publication,
                *family_plot_output_paths,
            ]
        ],
    resources:
        # CPU-only: overrides the profile's GPU defaults (an empty constraint selects any node).
        # The partition comes from the profile's set-resources.
        constraint="",
        gpu=0,
        runtime=20,
        mem_mb=8000,
        cpus_per_task=1,
    params:
        activate_venv_cmd=activate_venv_cmd,
        script_path=str(scripts_dir / "plot_linsep_comparison.py"),
        config_path=workflow_config_path,
        pretrain_root=str(pretrain_root),
        family_dir=family_plot_dir,
        family_flags=" ".join(f"--family-plot {family}" for family in plot_families),
    shell:
        """
        {params.activate_venv_cmd}

        python {params.script_path} --config {params.config_path} \
            --pretrain-root {params.pretrain_root} \
            --label-style both \
            --output {output.complete} \
            --publication-output {output.complete_publication} \
            --primary-output {output.primary} \
            --primary-publication-output {output.primary_publication} \
            --family-output-dir {params.family_dir} \
            {params.family_flags}
        """
