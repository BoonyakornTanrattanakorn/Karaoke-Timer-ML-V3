; Uika's setup for Windows, built with Inno Setup 6.7 (free, https://jrsoftware.org/isinfo.php):
;   ISCC installer\uika.iss     -> installer\out\Uika-Setup.exe
; It holds the program itself. Python, PyTorch and the models are downloaded by Uika.cmd at the first start; the setup asks
; which PyTorch (uika-build.txt) and where the models and caches go (uika-home.txt). No administrator rights.
; Without questions: Uika-Setup.exe /VERYSILENT [/DIR="app folder"] [/HOME="data folder"] [/BUILD=cpu|cuda]

#define Version ReadIni(AddBackslash(SourcePath) + "..\pyproject.toml", "project", "version")

[Setup]
AppId={{7C0E3B0B-52E5-4E0B-9C53-6B0D7A5F1A2E}
AppName=Uika
AppVersion={#Version}
AppVerName=Uika {#Version}
AppPublisher=Uika
AppPublisherURL=https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3
DefaultDirName={code:DefaultApp}
DisableDirPage=no
; the folder of an earlier Uika is no surprise, and OwnFolder below keeps out of folders with other things in them
DirExistsWarning=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
; Uika.cmd, started at the end, would inherit it, and it forbids the folder link uv makes for Python (error 448). It protects
; only setups with administrator rights.
RedirectionGuard=no
ArchitecturesAllowed=x64compatible
; also needed to see nvidia-smi, which 32-bit programs cannot
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
SourceDir=..
OutputDir=installer\out
OutputBaseFilename=Uika-Setup

[InstallDelete]
; An update replaces the program's own files and keeps .venv, so only what changed is downloaded
Type: filesandordirs; Name: "{app}\src\uika"
; Up to 0.2.1 the app was called Kugiri: remove that program and its shortcuts. Uika takes over the models.
Type: filesandordirs; Name: "{localappdata}\Kugiri\app"
Type: files; Name: "{autodesktop}\Kugiri.lnk"
Type: files; Name: "{autoprograms}\Kugiri.lnk"

[Files]
Source: "Uika.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "uv.lock"; DestDir: "{app}"; Flags: ignoreversion
Source: ".python-version"; DestDir: "{app}"; Flags: ignoreversion
Source: "README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "src\*"; DestDir: "{app}\src"; Excludes: "__pycache__,*.pyc"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{autoprograms}\Uika"; Filename: "{app}\Uika.cmd"; WorkingDir: "{app}"
Name: "{autodesktop}\Uika"; Filename: "{app}\Uika.cmd"; WorkingDir: "{app}"; Tasks: desktopicon

[Tasks]
Name: desktopicon; Description: "Put a shortcut on the desktop"

[Run]
Filename: "{app}\Uika.cmd"; WorkingDir: "{app}"; Description: "Start Uika now and download the rest ({code:DownloadText})"; Flags: postinstall nowait skipifsilent

[UninstallRun]
; \\?\: some file names in it are too long for the setup's own delete if the program is in a deep folder
Filename: "{cmd}"; Parameters: "/c rd /s /q ""\\?\{app}\.venv"""; Flags: runhidden; RunOnceId: "venv"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\src\uika"
Type: files; Name: "{app}\uika-build.txt"
Type: files; Name: "{app}\uika-home.txt"
Type: dirifempty; Name: "{app}\src"
Type: dirifempty; Name: "{app}"

[Code]
const
  { Megabytes, measured with version 0.3.1 }
  CudaApp = 3700;      { program folder: .venv with PyTorch for NVIDIA cards }
  CpuApp = 1100;       { the same with PyTorch for the processor }
  CudaData = 800;      { models with the voice separator, ffmpeg, Python, uv }
  CpuData = 600;       { the same without the voice separator }
  CudaDownload = 2900;
  CpuDownload = 800;

var
  BuildPage: TInputOptionWizardPage;
  HomePage: TInputDirWizardPage;
  AppSpace, HomeSpace: TNewStaticText;
  OldHome: String;  { uninstall: the folder to clean }

{ ---- sizes }

function Cuda: Boolean;
begin
  Result := BuildPage.SelectedValueIndex = 0;
end;

function Pick(IfCuda, IfCpu: Integer): Integer;
begin
  if Cuda then Result := IfCuda else Result := IfCpu;
end;

function GB(MB: Int64): String;
begin
  Result := IntToStr(MB div 1000) + '.' + IntToStr((MB mod 1000) div 100) + ' GB';
end;

function DownloadText(Param: String): String;
begin
  Result := GB(Pick(CudaDownload, CpuDownload));
end;

function DriveOf(Dir: String): String;
begin
  Result := Uppercase(ExtractFileDrive(Dir));
end;

function SameDrive: Boolean;
begin
  Result := DriveOf(WizardDirValue) = DriveOf(HomePage.Values[0]);
end;

{ What must be free on the drive of Dir. uv unpacks into its cache in the data folder first: on the same drive the
  program folder shares those files, on another one they are there twice until the installation is finished. }
function Needed(Dir: String): Integer;
begin
  Result := 0;
  if DriveOf(Dir) = DriveOf(WizardDirValue) then Result := Result + Pick(CudaApp, CpuApp);
  if DriveOf(Dir) = DriveOf(HomePage.Values[0]) then begin
    Result := Result + Pick(CudaData, CpuData);
    if not SameDrive then Result := Result + Pick(CudaApp, CpuApp);
  end;
end;

function FreeMB(Dir: String; var MB: Int64): Boolean;
var
  Free, Total: Int64;
begin
  Result := (DriveOf(Dir) <> '') and GetSpaceOnDisk64(AddBackslash(ExtractFileDrive(Dir)), Free, Total);
  if Result then MB := Free div 1000000;
end;

function FreeText(Dir: String): String;
var
  MB: Int64;
begin
  if FreeMB(Dir, MB) then Result := 'Free on ' + DriveOf(Dir) + ' ' + GB(MB) + '.' else Result := '';
end;

procedure ShowSpace(Sender: TObject);
begin
  AppSpace.Caption := 'This folder will use about ' + GB(Pick(CudaApp, CpuApp)) + '. ' + FreeText(WizardDirValue);
  HomeSpace.Caption := 'This folder will use about ' + GB(Pick(CudaData, CpuData)) + '. ' + FreeText(HomePage.Values[0]);
  if not SameDrive then
    HomeSpace.Caption := HomeSpace.Caption + #13#10 + 'While Uika is being installed, ' + GB(Pick(CudaApp, CpuApp)) +
      ' more is needed there for a moment, because the program is on another drive.';
end;

{ ---- the choices }

function DefaultApp(Param: String): String;
begin
  { where the installer up to 0.3.1 put it: that copy is updated }
  Result := ExpandConstant('{localappdata}\Uika\app');
  if not FileExists(Result + '\Uika.cmd') then Result := ExpandConstant('{autopf}\Uika');
end;

{ An NVIDIA card this PyTorch can use: RTX 20 / GTX 16 series or newer, as in gpu.py }
function HasCard: Boolean;
var
  Lines: TArrayOfString;
  Code, I, Dot: Integer;
  Answer: String;
begin
  Result := False;
  Answer := ExpandConstant('{tmp}\card.txt');
  if not Exec(ExpandConstant('{cmd}'), '/c nvidia-smi --query-gpu=compute_cap --format=csv,noheader > "' + Answer + '"', '',
              SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then exit;
  if LoadStringsFromFile(Answer, Lines) then
    for I := 0 to GetArrayLength(Lines) - 1 do begin
      Dot := Pos('.', Lines[I]);
      if Dot > 1 then
        if StrToIntDef(Copy(Lines[I], 1, Dot - 1), 0) * 10 + StrToIntDef(Copy(Lines[I], Dot + 1, 1), 0) >= 75 then Result := True;
    end;
end;

procedure InitializeWizard;
var
  Build, Home, Found: String;
begin
  if HasCard then begin
    Build := 'cuda';
    Found := 'This PC has an NVIDIA graphics card that Uika can use.';
  end else begin
    Build := 'cpu';
    Found := 'No NVIDIA graphics card that Uika can use was found (RTX 20 / GTX 16 series or newer), so "Processor only" is the right choice.';
  end;
  BuildPage := CreateInputOptionPage(wpWelcome, 'Graphics card or processor', 'Which version of Uika do you want?',
    Found + #13#10#13#10 + 'Both give the same quality. A 4-minute song takes about 20 seconds with an NVIDIA graphics card and 1 to 2 minutes with a recent processor, longer on an old one. ' +
    'You can change this later by running this setup again.', True, False);
  BuildPage.Add('NVIDIA graphics card:  uses ' + GB(CudaApp + CudaData) + ' of disk space, downloads ' + GB(CudaDownload));
  BuildPage.Add('Processor only:  uses ' + GB(CpuApp + CpuData) + ' of disk space, downloads ' + GB(CpuDownload));
  Build := ExpandConstant('{param:build|' + GetPreviousData('Build', Build) + '}');
  if Build = 'cuda' then BuildPage.SelectedValueIndex := 0 else BuildPage.SelectedValueIndex := 1;

  HomePage := CreateInputDirPage(wpSelectDir, 'Models and caches', 'Where should Uika keep the files it downloads?',
    'The AI models, ffmpeg, Python and the download cache go into this folder, and so do Uika''s settings. ' +
    'If you change it in an update, the models are downloaded again.', False, 'Uika');
  HomePage.Add('');
  Home := GetEnv('UIKA_APP_HOME');
  if Home = '' then Home := ExpandConstant('{localappdata}\Uika');
  HomePage.Values[0] := ExpandConstant('{param:home|' + GetPreviousData('Home', Home) + '}');

  AppSpace := TNewStaticText.Create(WizardForm);
  AppSpace.Parent := WizardForm.SelectDirPage;
  AppSpace.SetBounds(0, WizardForm.DirEdit.Top + WizardForm.DirEdit.Height + ScaleY(12), WizardForm.SelectDirPage.ClientWidth, ScaleY(34));
  AppSpace.AutoSize := False;
  AppSpace.WordWrap := True;
  WizardForm.DiskSpaceLabel.Visible := False;  { counts only the files inside this setup }
  HomeSpace := TNewStaticText.Create(WizardForm);
  HomeSpace.Parent := HomePage.Surface;
  HomeSpace.SetBounds(0, HomePage.Edits[0].Top + HomePage.Edits[0].Height + ScaleY(12), HomePage.SurfaceWidth, ScaleY(64));
  HomeSpace.AutoSize := False;
  HomeSpace.WordWrap := True;
  WizardForm.DirEdit.OnChange := @ShowSpace;
  HomePage.Edits[0].OnChange := @ShowSpace;
end;

procedure RegisterPreviousData(PreviousDataKey: Integer);
var
  Build: String;
begin
  if Cuda then Build := 'cuda' else Build := 'cpu';
  SetPreviousData(PreviousDataKey, 'Build', Build);
  SetPreviousData(PreviousDataKey, 'Home', HomePage.Values[0]);
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpSelectDir) or (CurPageID = HomePage.ID) then ShowSpace(nil);
end;

{ Never straight into a folder that has other things in it, such as D:\ }
function OwnFolder(Dir: String): String;
begin
  Result := RemoveBackslashUnlessRoot(Trim(Dir));
  if (Result <> '') and (Pos('uika', Lowercase(Result)) = 0) then Result := AddBackslash(Result) + 'Uika';
end;

function Enough(Dir: String): Boolean;
var
  MB: Int64;
begin
  Result := True;
  if FreeMB(Dir, MB) and (MB < Needed(Dir)) then
    Result := SuppressibleMsgBox('Drive ' + DriveOf(Dir) + ' has ' + GB(MB) + ' free, but Uika needs about ' + GB(Needed(Dir)) +
      ' there. Continue anyway?', mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDYES) = IDYES;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = wpSelectDir then
    WizardForm.DirEdit.Text := OwnFolder(WizardForm.DirEdit.Text)
  else if CurPageID = HomePage.ID then begin
    HomePage.Values[0] := OwnFolder(HomePage.Values[0]);
    { an update has most of it already }
    if not FileExists(AddBackslash(WizardDirValue) + '.venv\uika-sync-ok') then begin
      Result := Enough(WizardDirValue);
      if Result and not SameDrive then Result := Enough(HomePage.Values[0]);
    end;
  end;
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo, MemoComponentsInfo, MemoGroupInfo,
  MemoTasksInfo: String): String;
var
  Version: String;
begin
  if Cuda then Version := 'NVIDIA graphics card' else Version := 'Processor only';
  Result := 'Version:' + NewLine + Space + Version + NewLine + NewLine +
    'Program folder (' + GB(Pick(CudaApp, CpuApp)) + '):' + NewLine + Space + WizardDirValue + NewLine + NewLine +
    'Models and caches (' + GB(Pick(CudaData, CpuData)) + '):' + NewLine + Space + HomePage.Values[0] + NewLine + NewLine +
    'Disk space in total: about ' + GB(Pick(CudaApp + CudaData, CpuApp + CpuData)) + NewLine +
    'Still to download at the first start: about ' + DownloadText('') + NewLine + NewLine + MemoTasksInfo;
end;

procedure SaveLine(Name, Line: String);
var
  Lines: TArrayOfString;
begin
  SetArrayLength(Lines, 1);
  Lines[0] := Line;
  if not SaveStringsToUTF8FileWithoutBOM(ExpandConstant('{app}\') + Name, Lines, False) then
    RaiseException('Could not write ' + Name);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep <> ssPostInstall then exit;
  if Cuda then SaveLine('uika-build.txt', 'cuda') else SaveLine('uika-build.txt', 'cpu');
  SaveLine('uika-home.txt', RemoveBackslashUnlessRoot(HomePage.Values[0]));
end;

{ ---- uninstall }

function InitializeUninstall: Boolean;
begin
  OldHome := GetPreviousData('Home', '');  { gone once the program is removed }
  Result := True;
end;

{ rd and \\?\: DelTree leaves files with very long names behind }
procedure RemoveTree(Dir: String);
var
  Code: Integer;
begin
  if DirExists(Dir) then
    Exec(ExpandConstant('{cmd}'), '/c rd /s /q "\\?\' + Dir + '"', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Home: String;
begin
  if CurUninstallStep <> usPostUninstall then exit;
  Home := RemoveBackslashUnlessRoot(OldHome);
  if (Home = '') or not DirExists(Home) then exit;
  if SuppressibleMsgBox('Also delete the downloaded models, caches and settings in' + #13#10 + Home + '?', mbConfirmation,
                        MB_YESNO or MB_DEFBUTTON2, IDNO) <> IDYES then exit;
  { only what Uika makes itself }
  RemoveTree(Home + '\models\aligner');
  RemoveTree(Home + '\models\refiner');
  RemoveTree(Home + '\models\vocals');
  RemoveDir(Home + '\models');
  RemoveTree(Home + '\tools\ffmpeg');
  RemoveDir(Home + '\tools');
  RemoveTree(Home + '\uv');
  RemoveTree(Home + '\cache');
  RemoveTree(Home + '\python');
  DeleteFile(Home + '\settings.json');
  DeleteFile(Home + '\uika-app.log');
  RemoveDir(Home);
end;
