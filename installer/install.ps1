# Kugiri installer for Windows (no administrator rights). Right-click this file and choose "Run with PowerShell".
# It downloads Kugiri into %LOCALAPPDATA%\Kugiri\app, adds shortcuts to the desktop and the Start menu, and starts it.
# Run a newer one to update. KUGIRI_NO_START=1: only copy the program (no shortcuts, no start).
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'   # the progress bar makes Windows PowerShell download very slowly
    $version = '0.2.1'
    $url = "https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3/archive/refs/tags/v$version.zip"
    $kugiriHome = if ($env:KUGIRI_APP_HOME) { $env:KUGIRI_APP_HOME } else { Join-Path $env:LOCALAPPDATA 'Kugiri' }
    $app = Join-Path $kugiriHome 'app'
    $temp = Join-Path ([IO.Path]::GetTempPath()) ('kugiri-' + [guid]::NewGuid())
    try {
        Write-Host "`n  Installing Kugiri $version into $app`n"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        New-Item -ItemType Directory -Force $temp, $app | Out-Null
        Invoke-WebRequest -UseBasicParsing $url -OutFile "$temp\kugiri.zip"
        Expand-Archive -LiteralPath "$temp\kugiri.zip" -DestinationPath "$temp\files"
        $new = @(Get-ChildItem -LiteralPath "$temp\files" -Directory)[0].FullName
        # An update replaces the program's own files and keeps .venv, so only what changed is downloaded
        if (Test-Path -LiteralPath "$app\src") { Remove-Item -LiteralPath "$app\src" -Recurse -Force }
        Get-ChildItem -LiteralPath $new -Force | Copy-Item -Destination $app -Recurse -Force
        if ($env:KUGIRI_NO_START) { Write-Host '  Done.'; return }

        $shell = New-Object -ComObject WScript.Shell
        foreach ($folder in [Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs')) {
            $link = $shell.CreateShortcut((Join-Path $folder 'Kugiri.lnk'))
            $link.TargetPath = "$app\Kugiri.cmd"
            $link.WorkingDirectory = $app
            $link.Save()
        }
        Write-Host '  Start Kugiri from now on with its shortcut on the desktop or in the Start menu.'
        Start-Process -FilePath "$app\Kugiri.cmd" -WorkingDirectory $app
    } catch {
        Write-Host "`n  Could not install Kugiri: $_" -ForegroundColor Red
        Write-Host '  Please check your internet connection and try again.'
        if ($env:KUGIRI_NO_START) { throw }
        Read-Host '  Press Enter to close' | Out-Null
    } finally {
        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
    }
}
