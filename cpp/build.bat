@echo off
setlocal
cd /d "%~dp0"
rem Builds Mosaic Mask (the window) and mosaic-cli (Release) and dist\MosaicMask-win64.zip.
rem Needs Visual Studio 2022 (C++), CMake and OpenCV 4.10 for Windows (OpenCV_DIR, or D:\cc\_src\opencv-dl\opencv\build);
rem SDL2, Dear ImGui, ONNX Runtime and miniaudio come by themselves on the first build.
if not exist "external\SDL2-2.30.9\cmake" (
    echo Getting SDL2's development package, once...
    if not exist external mkdir external
    curl -sL -o external\SDL2-devel.zip https://github.com/libsdl-org/SDL/releases/download/release-2.30.9/SDL2-devel-2.30.9-VC.zip || goto :error
    tar -xf external\SDL2-devel.zip -C external || goto :error
    del external\SDL2-devel.zip
)
set "ORT_OK=1"
if not exist "external\onnxruntime\onnxruntime.dll" set "ORT_OK="
findstr /c:"OrtApi" "external\onnxruntime\onnxruntime_c_api.h" >nul 2>nul || set "ORT_OK="
if not defined ORT_OK (
    echo Getting ONNX Runtime 1.20.1, once...
    if not exist external\onnxruntime mkdir external\onnxruntime
    curl -sL -o external\ort.nupkg https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.20.1 || goto :error
    mkdir external\nug 2>nul
    tar -xf external\ort.nupkg -C external\nug runtimes/win-x64/native/onnxruntime.dll build/native/include || goto :error
    copy /y external\nug\runtimes\win-x64\native\onnxruntime.dll external\onnxruntime\ >nul
    copy /y external\nug\build\native\include\*.h external\onnxruntime\ >nul
    rmdir /s /q external\nug
    del external\ort.nupkg
)
if not defined BUILD_DIR set "BUILD_DIR=build"
rem OpenCV: OpenCV_DIR if set, else the copy in D:\cc\_src, else download the official 4.10 Windows build once
if not defined OpenCV_DIR if not exist "D:\cc\_src\opencv-dl\opencv\build\OpenCVConfig.cmake" (
    if not exist "external\opencv\build\OpenCVConfig.cmake" (
        echo Getting OpenCV 4.10 for Windows, once ^(about 90 MB^)...
        if not exist external mkdir external
        curl -sL -o external\opencv.exe https://github.com/opencv/opencv/releases/download/4.10.0/opencv-4.10.0-windows.exe || goto :error
        external\opencv.exe -o"external" -y >nul || goto :error
        del external\opencv.exe
    )
    set "OpenCV_DIR=%CD%\external\opencv\build"
)
cmake -B %BUILD_DIR% -G "Visual Studio 17 2022" -A x64 -DMOSAIC_GUI=ON || goto :error
cmake --build %BUILD_DIR% --config Release || goto :error
if exist dist\MosaicMask rmdir /s /q dist\MosaicMask
mkdir dist\MosaicMask
for %%f in (MosaicMask.exe mosaic-cli.exe SDL2.dll onnxruntime.dll opencv_world4100.dll opencv_videoio_ffmpeg4100_64.dll) do copy /y %BUILD_DIR%\Release\%%f dist\MosaicMask\ >nul || goto :error
for %%d in (assets lang models) do xcopy /e /i /q /y %BUILD_DIR%\Release\%%d dist\MosaicMask\%%d >nul
if exist dist\MosaicMask\lang\make_packs.py del dist\MosaicMask\lang\make_packs.py
rem the sample strangers (AI-generated people), copied into Documents\Mosaic Mask\faces on the first start
xcopy /i /q /y ..\faces\*.* dist\MosaicMask\faces >nul
rem Microsoft's Visual C++ runtime
set "CRT="
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -find VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT`) do set "CRT=%%i"
if not defined CRT echo Visual C++ runtime folder not found, is Visual Studio 2022 installed?& goto :error
xcopy /q /y "%CRT%\*.dll" dist\MosaicMask\ >nul || goto :error
for %%f in (..\README.md ..\LICENSE install.bat install.ps1) do if exist %%f copy /y %%f dist\MosaicMask\ >nul
if exist dist\MosaicMask-win64.zip del dist\MosaicMask-win64.zip
"%SystemRoot%\System32\tar.exe" -a -c -f dist\MosaicMask-win64.zip -C dist MosaicMask || goto :error
echo Built: dist\MosaicMask-win64.zip
if exist "%LOCALAPPDATA%\Programs\Mosaic Mask\MosaicMask.exe" call "%~dp0install.bat" --quiet
exit /b 0
:error
echo Build failed, see above.
exit /b 1
