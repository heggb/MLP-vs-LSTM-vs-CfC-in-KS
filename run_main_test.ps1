param(
    [switch]$Extended,
    [switch]$IncludeScalingStudy,
    [switch]$IncludeRegimeSweep,
    [switch]$SkipPrepare,
    [switch]$SkipTraining,
    [switch]$SkipCollect,
    [switch]$SkipPlots,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"

function Resolve-PythonCommand {
    param([string]$Preferred)

    if ($Preferred -and $Preferred.Trim().Length -gt 0) {
        return $Preferred
    }

    foreach ($candidate in @("py", "python", "python3")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) {
            return $candidate
        }
    }

    throw "Python was not found. Install Python or start the script with -PythonExe <path>."
}

$PY = Resolve-PythonCommand -Preferred $PythonExe
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$BaselineSeeds = 1..5
$SweepSeeds = 1..5
$ScalingSeeds = 1..5
$RegimeSeeds = 1..5

$SensorSweepValues = @(8, 16, 24, 32)
$NoiseSweepValues = @(0.0, 0.02, 0.05, 0.10)
$DtObsSweepValues = @(1, 2, 4, 8)
$RegimeSweepConfigs = @(
    "configs/regime/noisy_noisy.yaml",
    "configs/regime/clean_noisy.yaml",
    "configs/regime/clean_clean.yaml"
)

$ReconstructionConfigs = @(
    @{ Label = "MLP";  Config = "configs/experiment/mlp_reconstruction_large.yaml" },
    @{ Label = "LSTM"; Config = "configs/experiment/lstm_reconstruction_large.yaml" },
    @{ Label = "CfC";  Config = "configs/experiment/cfc_reconstruction_matched.yaml" }
)
$ForecastingConfigs = @(
    @{ Label = "MLP";  Config = "configs/experiment/mlp_forecasting_large.yaml" },
    @{ Label = "LSTM"; Config = "configs/experiment/lstm_forecasting_large.yaml" },
    @{ Label = "CfC";  Config = "configs/experiment/cfc_forecasting_matched.yaml" }
)
$CoreModelConfigNames = @("mlp_large", "lstm_large", "cfc_matched")

Write-Host "Project root: $ProjectRoot"
Write-Host "Python command: $PY"
Write-Host "Controlled core trio: $($CoreModelConfigNames -join ', ')"

function Invoke-Step {
    param(
        [Parameter(Mandatory = $true)][string]$Title,
        [Parameter(Mandatory = $true)][string[]]$Args
    )

    Write-Host ""
    Write-Host ("=" * 90)
    Write-Host $Title
    Write-Host ("=" * 90)
    Write-Host "$PY $($Args -join ' ')"

    & $PY @Args
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $PY $($Args -join ' ')"
    }
}

function Prepare-Dataset {
    param(
        [Parameter(Mandatory = $true)][string]$Title,
        [Parameter(Mandatory = $true)][string]$Config,
        [Parameter(Mandatory = $true)][int]$Seed,
        [string[]]$ExtraArgs = @()
    )

    $args = @(
        "-m", "src.experiments.prepare_datasets",
        "--config", $Config,
        "--override-seed", "$Seed",
        "--num-trajectories", "64",
        "--n-steps", "200",
        "--transient-steps", "2000"
    ) + $ExtraArgs

    Invoke-Step -Title $Title -Args $args
}

function Start-Run {
    param(
        [Parameter(Mandatory = $true)][string]$Title,
        [Parameter(Mandatory = $true)][string]$Config,
        [Parameter(Mandatory = $true)][int]$Seed,
        [string[]]$ExtraArgs = @()
    )

    $args = @(
        "-m", "src.experiments.run_baseline",
        "--config", $Config,
        "--override-seed", "$Seed",
        "--num-trajectories", "64",
        "--n-steps", "200",
        "--transient-steps", "2000",
        "--use-dataset-cache"
    ) + $ExtraArgs

    Invoke-Step -Title $Title -Args $args
}

function Run-CoreSweep {
    param(
        [Parameter(Mandatory = $true)][string]$SweepName,
        [Parameter(Mandatory = $true)][hashtable[]]$Configs,
        [Parameter(Mandatory = $true)][int[]]$Seeds,
        [string[]]$ExtraArgs = @(),
        [scriptblock]$TitleFormatter = $null,
        [switch]$PrepareOnly
    )

    foreach ($seed in $Seeds) {
        foreach ($entry in $Configs) {
            if ($TitleFormatter) {
                $title = & $TitleFormatter $entry $seed
            }
            else {
                $title = "$SweepName | seed=$seed | $($entry.Label)"
            }

            if ($PrepareOnly) {
                Prepare-Dataset -Title $title -Config $entry.Config -Seed $seed -ExtraArgs $ExtraArgs
            }
            else {
                Start-Run -Title $title -Config $entry.Config -Seed $seed -ExtraArgs $ExtraArgs
            }
        }
    }
}

if (-not $SkipPrepare) {
    Run-CoreSweep -SweepName "PREP reconstruction baseline" -Configs $ReconstructionConfigs -Seeds $BaselineSeeds -PrepareOnly
    Run-CoreSweep -SweepName "PREP forecasting baseline" -Configs $ForecastingConfigs -Seeds $BaselineSeeds -PrepareOnly

    foreach ($seed in $SweepSeeds) {
        foreach ($sensors in $SensorSweepValues) {
            Run-CoreSweep -SweepName "PREP sensor sweep reconstruction" -Configs $ReconstructionConfigs -Seeds @($seed) -ExtraArgs @("--override-n-sensors", "$sensors") -TitleFormatter {
                param($entry, $seedValue)
                "PREP sensor sweep reconstruction | seed=$seedValue | sensors=$sensors | $($entry.Label)"
            } -PrepareOnly

            Run-CoreSweep -SweepName "PREP sensor sweep forecasting" -Configs $ForecastingConfigs -Seeds @($seed) -ExtraArgs @("--override-n-sensors", "$sensors") -TitleFormatter {
                param($entry, $seedValue)
                "PREP sensor sweep forecasting | seed=$seedValue | sensors=$sensors | $($entry.Label)"
            } -PrepareOnly
        }
    }

    if ($Extended) {
        foreach ($seed in $SweepSeeds) {
            foreach ($noise in $NoiseSweepValues) {
                Run-CoreSweep -SweepName "PREP noise sweep reconstruction" -Configs $ReconstructionConfigs -Seeds @($seed) -ExtraArgs @("--override-noise-level", "$noise") -TitleFormatter {
                    param($entry, $seedValue)
                    "PREP noise sweep reconstruction | seed=$seedValue | noise=$noise | $($entry.Label)"
                } -PrepareOnly

                Run-CoreSweep -SweepName "PREP noise sweep forecasting" -Configs $ForecastingConfigs -Seeds @($seed) -ExtraArgs @("--override-noise-level", "$noise") -TitleFormatter {
                    param($entry, $seedValue)
                    "PREP noise sweep forecasting | seed=$seedValue | noise=$noise | $($entry.Label)"
                } -PrepareOnly
            }
        }

        foreach ($seed in $SweepSeeds) {
            foreach ($dtobs in $DtObsSweepValues) {
                Run-CoreSweep -SweepName "PREP dtobs sweep reconstruction" -Configs $ReconstructionConfigs -Seeds @($seed) -ExtraArgs @("--override-dt-obs-stride", "$dtobs") -TitleFormatter {
                    param($entry, $seedValue)
                    "PREP dtobs sweep reconstruction | seed=$seedValue | dtobs=$dtobs | $($entry.Label)"
                } -PrepareOnly

                Run-CoreSweep -SweepName "PREP dtobs sweep forecasting" -Configs $ForecastingConfigs -Seeds @($seed) -ExtraArgs @("--override-dt-obs-stride", "$dtobs") -TitleFormatter {
                    param($entry, $seedValue)
                    "PREP dtobs sweep forecasting | seed=$seedValue | dtobs=$dtobs | $($entry.Label)"
                } -PrepareOnly
            }
        }
    }

    if ($IncludeRegimeSweep) {
        foreach ($seed in $RegimeSeeds) {
            foreach ($regimeConfig in $RegimeSweepConfigs) {
                $regimeName = [System.IO.Path]::GetFileNameWithoutExtension($regimeConfig)
                Run-CoreSweep -SweepName "PREP regime sweep reconstruction" -Configs $ReconstructionConfigs -Seeds @($seed) -ExtraArgs @("--override-regime-config", $regimeConfig) -TitleFormatter {
                    param($entry, $seedValue)
                    "PREP regime sweep reconstruction | seed=$seedValue | regime=$regimeName | $($entry.Label)"
                } -PrepareOnly

                Run-CoreSweep -SweepName "PREP regime sweep forecasting" -Configs $ForecastingConfigs -Seeds @($seed) -ExtraArgs @("--override-regime-config", $regimeConfig) -TitleFormatter {
                    param($entry, $seedValue)
                    "PREP regime sweep forecasting | seed=$seedValue | regime=$regimeName | $($entry.Label)"
                } -PrepareOnly
            }
        }
    }
}

if (-not $SkipTraining) {
    Run-CoreSweep -SweepName "Reconstruction baseline" -Configs $ReconstructionConfigs -Seeds $BaselineSeeds
    Run-CoreSweep -SweepName "Forecasting baseline" -Configs $ForecastingConfigs -Seeds $BaselineSeeds

    foreach ($seed in $SweepSeeds) {
        foreach ($sensors in $SensorSweepValues) {
            Run-CoreSweep -SweepName "Sensor sweep reconstruction" -Configs $ReconstructionConfigs -Seeds @($seed) -ExtraArgs @("--override-n-sensors", "$sensors") -TitleFormatter {
                param($entry, $seedValue)
                "Sensor sweep reconstruction | seed=$seedValue | sensors=$sensors | $($entry.Label)"
            }

            Run-CoreSweep -SweepName "Sensor sweep forecasting" -Configs $ForecastingConfigs -Seeds @($seed) -ExtraArgs @("--override-n-sensors", "$sensors") -TitleFormatter {
                param($entry, $seedValue)
                "Sensor sweep forecasting | seed=$seedValue | sensors=$sensors | $($entry.Label)"
            }
        }
    }

    if ($Extended) {
        foreach ($seed in $SweepSeeds) {
            foreach ($noise in $NoiseSweepValues) {
                Run-CoreSweep -SweepName "Noise sweep reconstruction" -Configs $ReconstructionConfigs -Seeds @($seed) -ExtraArgs @("--override-noise-level", "$noise") -TitleFormatter {
                    param($entry, $seedValue)
                    "Noise sweep reconstruction | seed=$seedValue | noise=$noise | $($entry.Label)"
                }

                Run-CoreSweep -SweepName "Noise sweep forecasting" -Configs $ForecastingConfigs -Seeds @($seed) -ExtraArgs @("--override-noise-level", "$noise") -TitleFormatter {
                    param($entry, $seedValue)
                    "Noise sweep forecasting | seed=$seedValue | noise=$noise | $($entry.Label)"
                }
            }
        }

        foreach ($seed in $SweepSeeds) {
            foreach ($dtobs in $DtObsSweepValues) {
                Run-CoreSweep -SweepName "dtobs sweep reconstruction" -Configs $ReconstructionConfigs -Seeds @($seed) -ExtraArgs @("--override-dt-obs-stride", "$dtobs") -TitleFormatter {
                    param($entry, $seedValue)
                    "dtobs sweep reconstruction | seed=$seedValue | dtobs=$dtobs | $($entry.Label)"
                }

                Run-CoreSweep -SweepName "dtobs sweep forecasting" -Configs $ForecastingConfigs -Seeds @($seed) -ExtraArgs @("--override-dt-obs-stride", "$dtobs") -TitleFormatter {
                    param($entry, $seedValue)
                    "dtobs sweep forecasting | seed=$seedValue | dtobs=$dtobs | $($entry.Label)"
                }
            }
        }

        Invoke-Step -Title "Persistence oracle" -Args @(
            "-m", "src.experiments.run_persistence_baseline",
            "--config", "configs/experiment/mlp_forecasting_large.yaml",
            "--override-regime-config", "configs/regime/noisy_noisy.yaml",
            "--override-horizon", "50",
            "--override-n-sensors", "32",
            "--override-dt-obs-stride", "1",
            "--num-trajectories", "64",
            "--n-steps", "200",
            "--transient-steps", "2000"
        )
    }

    if ($IncludeScalingStudy) {
        foreach ($seed in $ScalingSeeds) {
            foreach ($task in @("reconstruction", "forecasting")) {
                foreach ($size in @("small", "base", "large")) {
                    foreach ($model in @("mlp", "lstm", "cfc")) {
                        $config = "configs/experiment/${model}_${task}_base.yaml"
                        $modelConfig = "configs/model/${model}_${size}.yaml"
                        Start-Run -Title "Scaling study | task=$task | model=$model | size=$size | seed=$seed" -Config $config -Seed $seed -ExtraArgs @("--override-model-config", $modelConfig)
                    }
                }
            }
        }
    }

    if ($IncludeRegimeSweep) {
        foreach ($seed in $RegimeSeeds) {
            foreach ($regimeConfig in $RegimeSweepConfigs) {
                $regimeName = [System.IO.Path]::GetFileNameWithoutExtension($regimeConfig)
                Run-CoreSweep -SweepName "Regime sweep reconstruction" -Configs $ReconstructionConfigs -Seeds @($seed) -ExtraArgs @("--override-regime-config", $regimeConfig) -TitleFormatter {
                    param($entry, $seedValue)
                    "Regime sweep reconstruction | seed=$seedValue | regime=$regimeName | $($entry.Label)"
                }

                Run-CoreSweep -SweepName "Regime sweep forecasting" -Configs $ForecastingConfigs -Seeds @($seed) -ExtraArgs @("--override-regime-config", $regimeConfig) -TitleFormatter {
                    param($entry, $seedValue)
                    "Regime sweep forecasting | seed=$seedValue | regime=$regimeName | $($entry.Label)"
                }
            }
        }
    }
}

if (-not $SkipCollect) {
    Invoke-Step -Title "Collect results" -Args @("-m", "src.experiments.collect_results")
}

if (-not $SkipPlots) {
    Invoke-Step -Title "Plot reconstruction baseline" -Args (@(
        "-m", "src.experiments.plot_results",
        "--input", "outputs/tables/aggregate_results.csv",
        "--task", "reconstruction",
        "--regime-train-input", "noisy",
        "--regime-test-input", "noisy",
        "--n-sensors", "32",
        "--window", "12",
        "--horizon", "150",
        "--noise-level", "0.02",
        "--dt-obs-stride", "1",
        "--num-trajectories", "64",
        "--n-steps", "200",
        "--transient-steps", "2000",
        "--normalization-enabled", "on",
        "--model-config-names"
    ) + $CoreModelConfigNames)

    Invoke-Step -Title "Plot forecasting baseline" -Args (@(
        "-m", "src.experiments.plot_results",
        "--input", "outputs/tables/aggregate_results.csv",
        "--task", "forecasting",
        "--regime-train-input", "noisy",
        "--regime-test-input", "noisy",
        "--n-sensors", "32",
        "--window", "12",
        "--horizon", "50",
        "--noise-level", "0.05",
        "--dt-obs-stride", "1",
        "--num-trajectories", "64",
        "--n-steps", "200",
        "--transient-steps", "2000",
        "--normalization-enabled", "on",
        "--model-config-names"
    ) + $CoreModelConfigNames)

    Invoke-Step -Title "Plot sensor sweep reconstruction" -Args (@(
        "-m", "src.experiments.plot_sensor_sweep",
        "--input", "outputs/tables/all_results.csv",
        "--task", "reconstruction",
        "--window", "12",
        "--horizon", "150",
        "--noise-level", "0.02",
        "--dt-obs-stride", "1",
        "--regime-train-input", "noisy",
        "--regime-test-input", "noisy",
        "--model-config-names"
    ) + $CoreModelConfigNames)

    Invoke-Step -Title "Plot sensor sweep forecasting" -Args (@(
        "-m", "src.experiments.plot_sensor_sweep",
        "--input", "outputs/tables/all_results.csv",
        "--task", "forecasting",
        "--window", "12",
        "--horizon", "50",
        "--noise-level", "0.05",
        "--dt-obs-stride", "1",
        "--regime-train-input", "noisy",
        "--regime-test-input", "noisy",
        "--model-config-names"
    ) + $CoreModelConfigNames)

    if ($Extended) {
        Invoke-Step -Title "Plot noise sweep reconstruction" -Args (@(
            "-m", "src.experiments.plot_noise_sweep",
            "--input", "outputs/tables/all_results.csv",
            "--task", "reconstruction",
            "--sensors", "32",
            "--window", "12",
            "--horizon", "150",
            "--dt-obs-stride", "1",
            "--regime-train-input", "noisy",
            "--regime-test-input", "noisy",
            "--model-config-names"
        ) + $CoreModelConfigNames)

        Invoke-Step -Title "Plot noise sweep forecasting" -Args (@(
            "-m", "src.experiments.plot_noise_sweep",
            "--input", "outputs/tables/all_results.csv",
            "--task", "forecasting",
            "--sensors", "32",
            "--window", "12",
            "--horizon", "50",
            "--dt-obs-stride", "1",
            "--regime-train-input", "noisy",
            "--regime-test-input", "noisy",
            "--model-config-names"
        ) + $CoreModelConfigNames)

        Invoke-Step -Title "Plot temporal resolution sweep reconstruction" -Args (@(
            "-m", "src.experiments.plot_dtobs_sweep",
            "--input", "outputs/tables/all_results.csv",
            "--task", "reconstruction",
            "--sensors", "32",
            "--window", "12",
            "--horizon", "150",
            "--noise-level", "0.02",
            "--regime-train-input", "noisy",
            "--regime-test-input", "noisy",
            "--model-config-names"
        ) + $CoreModelConfigNames)

        Invoke-Step -Title "Plot temporal resolution sweep forecasting" -Args (@(
            "-m", "src.experiments.plot_dtobs_sweep",
            "--input", "outputs/tables/all_results.csv",
            "--task", "forecasting",
            "--sensors", "32",
            "--window", "12",
            "--horizon", "50",
            "--noise-level", "0.05",
            "--regime-train-input", "noisy",
            "--regime-test-input", "noisy",
            "--model-config-names"
        ) + $CoreModelConfigNames)
    }

    if ($IncludeScalingStudy) {
        Invoke-Step -Title "Plot scaling study reconstruction" -Args @(
            "-m", "src.experiments.plot_scaling_study",
            "--input", "outputs/tables/all_results.csv",
            "--task", "reconstruction",
            "--sensors", "32",
            "--window", "12",
            "--horizon", "150",
            "--noise-level", "0.02",
            "--dt-obs-stride", "1",
            "--regime-train-input", "noisy",
            "--regime-test-input", "noisy"
        )
        Invoke-Step -Title "Plot scaling study forecasting" -Args @(
            "-m", "src.experiments.plot_scaling_study",
            "--input", "outputs/tables/all_results.csv",
            "--task", "forecasting",
            "--sensors", "32",
            "--window", "12",
            "--horizon", "50",
            "--noise-level", "0.05",
            "--dt-obs-stride", "1",
            "--regime-train-input", "noisy",
            "--regime-test-input", "noisy"
        )
    }

    if ($IncludeRegimeSweep) {
        Invoke-Step -Title "Plot regime sweep reconstruction" -Args (@(
            "-m", "src.experiments.plot_regime_sweep",
            "--input", "outputs/tables/all_results.csv",
            "--task", "reconstruction",
            "--sensors", "32",
            "--window", "12",
            "--horizon", "150",
            "--noise-level", "0.02",
            "--dt-obs-stride", "1",
            "--model-config-names"
        ) + $CoreModelConfigNames)

        Invoke-Step -Title "Plot regime sweep forecasting" -Args (@(
            "-m", "src.experiments.plot_regime_sweep",
            "--input", "outputs/tables/all_results.csv",
            "--task", "forecasting",
            "--sensors", "32",
            "--window", "12",
            "--horizon", "50",
            "--noise-level", "0.05",
            "--dt-obs-stride", "1",
            "--model-config-names"
        ) + $CoreModelConfigNames)
    }
}

Write-Host ""
Write-Host "Completed."
Write-Host "  outputs/datasets"
Write-Host "  outputs/tables/all_results.csv"
Write-Host "  outputs/tables/aggregate_results.csv"
Write-Host "  outputs/plots"
