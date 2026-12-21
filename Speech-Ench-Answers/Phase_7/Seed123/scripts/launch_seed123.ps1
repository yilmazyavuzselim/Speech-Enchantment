<#
.SYNOPSIS
    Detached local launcher for Phase 7 Seed 123 Loss Ablation Experiments.
    Runs completely independently of any active Antigravity session.

.EXAMPLE
    # Launch a single arm detached in background (safe to close terminal/Antigravity):
    .\Speech-Ench-Answers\Phase_7\Seed123\scripts\launch_seed123.ps1 -Arm l1_only

    # Resume an interrupted arm:
    .\Speech-Ench-Answers\Phase_7\Seed123\scripts\launch_seed123.ps1 -Arm l1_only -Resume

    # Launch all 3 arms sequentially in a single detached PowerShell process:
    .\Speech-Ench-Answers\Phase_7\Seed123\scripts\launch_seed123.ps1 -Arm all -Resume
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("l1_only", "mr_stft_only", "combined_loss", "all")]
    [string]$Arm,

    [switch]$Resume,
    [switch]$Foreground,
    [string]$PythonExe = "C:\Users\yilma\.gemini\antigravity\brain\cb67b06c-f254-49a6-8af5-b686177c1a06\scratch\phase6b_venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = "C:\Projects\Speech-Enhancement"
$Runner   = Join-Path $RepoRoot "Speech-Ench-Answers\Phase_7\Seed123\scripts\run_seed123_arm.py"
$CfgDir   = Join-Path $RepoRoot "Speech-Ench-Answers\Phase_7\Seed123\configs"
$LogDir   = Join-Path $RepoRoot "experiments\phase7_seed123\logs"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

$armsToRun = if ($Arm -eq "all") { @("l1_only", "mr_stft_only", "combined_loss") } else { @($Arm) }
$resumeFlag = if ($Resume) { "--resume" } else { "" }

if ($Foreground) {
    Set-Location $RepoRoot
    foreach ($a in $armsToRun) {
        $cfg = Join-Path $CfgDir "${a}_seed123.json"
        $log = Join-Path $LogDir "${a}_seed123.log"
        Write-Host "Running $a in foreground (tee -> $log)..."
        if ($Resume) {
            & $PythonExe $Runner --config $cfg --resume 2>&1 | Tee-Object -FilePath $log -Append
        } else {
            & $PythonExe $Runner --config $cfg 2>&1 | Tee-Object -FilePath $log -Append
        }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    exit 0
}

# Build detached sequential command block
$cmds = @("Set-Location '$RepoRoot'")
foreach ($a in $armsToRun) {
    $cfg = Join-Path $CfgDir "${a}_seed123.json"
    $log = Join-Path $LogDir "${a}_seed123.log"
    $err = Join-Path $LogDir "${a}_seed123.err.log"
    $cmds += "& '$PythonExe' '$Runner' --config '$cfg' $resumeFlag 1>> '$log' 2>> '$err'"
    $cmds += "if (`$LASTEXITCODE -ne 0) { exit `$LASTEXITCODE }"
}
$joined = $cmds -join "; "
$encoded = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($joined))

$proc = Start-Process -FilePath "powershell.exe" `
    -ArgumentList @("-NoProfile", "-WindowStyle", "Hidden", "-EncodedCommand", $encoded) `
    -WorkingDirectory $RepoRoot `
    -PassThru

Write-Host "Detached local training process started successfully (independent of Antigravity)."
Write-Host "  Launcher PID : $($proc.Id)"
Write-Host "  Arm(s)       : $($armsToRun -join ', ')"
Write-Host "  Resume Mode  : $($Resume.IsPresent)"
Write-Host "  Logs Folder  : $LogDir"
Write-Host "  Status Files : $RepoRoot\experiments\phase7_seed123\<arm>\status.json"
