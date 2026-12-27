$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$sourceRoot = Join-Path $projectRoot 'src'
$studyRoot = Join-Path $projectRoot 'studies/topology_sensor_placement_hbta'
$previousPath = $env:PYTHONPATH
try {
    python (Join-Path $projectRoot 'scripts/prepare_inputs.py')
    if ($LASTEXITCODE -ne 0) { throw 'Input preparation failed.' }
    $env:PYTHONPATH = $sourceRoot
    Push-Location $studyRoot
    try {
        # Response weights and restoration paths
        python src\run_virtual_damage_placement.py --config configs\virtual_damage_pareto.json --sensitivity-only
        if ($LASTEXITCODE -ne 0) { throw 'q_md generation failed.' }
        python src\run_topology_coverage_restoration.py --output outputs\topology_coverage_restoration_10sensor --selection-only
        if ($LASTEXITCODE -ne 0) { throw 'Restoration-priority generation failed.' }
        python src\make_hbta_system_context_figure.py `
            --source-npz ..\..\data\derived\hbta\edge_spectra_multicondition_10s.npz `
            --repository ..\..\src `
            --output-stem outputs\topology_coverage_restoration\figures\fig_hbta_sensor_topology_wide
        if ($LASTEXITCODE -ne 0) { throw 'HBTA system-context figure generation failed.' }
        python src\make_topology_coverage_concept_figure.py
        if ($LASTEXITCODE -ne 0) { throw 'Topology-coverage concept figure generation failed.' }
        python src\make_topology_coverage_restoration_figures.py
        if ($LASTEXITCODE -ne 0) { throw 'Restoration figure generation failed.' }
        python src\make_physical_consistency_analysis.py
        if ($LASTEXITCODE -ne 0) { throw 'DS1 physical-consistency analysis failed.' }
        python src\make_physical_consistency_figure.py
        if ($LASTEXITCODE -ne 0) { throw 'DS1 physical-consistency figure generation failed.' }

        # Multistate analysis
        python src\make_link_level_all_states.py
        if ($LASTEXITCODE -ne 0) { throw 'Multistate link-level analysis failed.' }
        python src\make_fig7_all_states.py
        if ($LASTEXITCODE -ne 0) { throw 'Multistate Figure 7 generation failed.' }
        python src\make_restoration_baselines.py
        if ($LASTEXITCODE -ne 0) { throw 'Restoration comparison failed.' }
        python src\make_spring_model_figure.py
        if ($LASTEXITCODE -ne 0) { throw 'Multistate spring-model figure generation failed.' }
    }
    finally {
        Pop-Location
    }

    python (Join-Path $projectRoot 'scripts\generate_tables.py')
    if ($LASTEXITCODE -ne 0) { throw 'LaTeX table generation failed.' }
    python (Join-Path $projectRoot 'scripts\verify_results.py')
    if ($LASTEXITCODE -ne 0) { throw 'Multistate scientific-result verification failed.' }
} finally {
    $env:PYTHONPATH = $previousPath
}
