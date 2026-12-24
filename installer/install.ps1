# Uika installer for Windows (no administrator rights). Right-click this file and choose "Run with PowerShell".
# It downloads Uika into %LOCALAPPDATA%\Uika\app, adds shortcuts to the desktop and the Start menu, and starts it.
# Run a newer one to update. UIKA_NO_START=1: only copy the program (no shortcuts, no start).
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'   # the progress bar makes Windows PowerShell download very slowly
    $version = '0.3.1'
    $url = "https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3/archive/refs/tags/v$version.zip"
    $uikaHome = if ($env:UIKA_APP_HOME) { $env:UIKA_APP_HOME } else { Join-Path $env:LOCALAPPDATA 'Uika' }
    $app = Join-Path $uikaHome 'app'
    $temp = Join-Path ([IO.Path]::GetTempPath()) ('uika-' + [guid]::NewGuid())
    try {
        Write-Host "`n  Installing Uika $version into $app`n"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        New-Item -ItemType Directory -Force $temp, $app | Out-Null
        Invoke-WebRequest -UseBasicParsing $url -OutFile "$temp\uika.zip"
        Expand-Archive -LiteralPath "$temp\uika.zip" -DestinationPath "$temp\files"
        $new = @(Get-ChildItem -LiteralPath "$temp\files" -Directory)[0].FullName
        # An update replaces the program's own files and keeps .venv, so only what changed is downloaded
        if (Test-Path -LiteralPath "$app\src") { Remove-Item -LiteralPath "$app\src" -Recurse -Force }
        Get-ChildItem -LiteralPath $new -Force | Copy-Item -Destination $app -Recurse -Force
        if ($env:UIKA_NO_START) { Write-Host '  Done.'; return }

        # Up to 0.2.1 the app was called Kugiri: remove that program and its shortcuts. Uika takes over the models.
        $old = Join-Path $env:LOCALAPPDATA 'Kugiri'
        if (-not $env:UIKA_APP_HOME -and (Test-Path -LiteralPath "$old\app")) {
            Remove-Item -LiteralPath "$old\app" -Recurse -Force -ErrorAction SilentlyContinue
            foreach ($folder in [Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs')) {
                Remove-Item -LiteralPath (Join-Path $folder 'Kugiri.lnk') -Force -ErrorAction SilentlyContinue
            }
        }

        $shell = New-Object -ComObject WScript.Shell
        foreach ($folder in [Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs')) {
            $link = $shell.CreateShortcut((Join-Path $folder 'Uika.lnk'))
            $link.TargetPath = "$app\Uika.cmd"
            $link.WorkingDirectory = $app
            $link.Save()
        }
        Write-Host '  Start Uika from now on with its shortcut on the desktop or in the Start menu.'
        Start-Process -FilePath "$app\Uika.cmd" -WorkingDirectory $app
    } catch {
        Write-Host "`n  Could not install Uika: $_" -ForegroundColor Red
        Write-Host '  Please check your internet connection and try again.'
        if ($env:UIKA_NO_START) { throw }
        Read-Host '  Press Enter to close' | Out-Null
    } finally {
        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
    }
}
