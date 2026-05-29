@echo off
setlocal EnableDelayedExpansion

:: Path to the original script and dataset
set ORIGINAL_SCRIPT=test_grasp.py
set DATASET_PATH=D:\Internship\2025_Spring\Data\dexgraspnet

:: Count total objects
set COUNT=0
for /d %%i in ("%DATASET_PATH%\*") do (
    set /a COUNT+=1
)
set TOTAL_OBJECTS=%COUNT%

echo [INFO] Found %TOTAL_OBJECTS% object codes to process
echo [INFO] Starting sequential execution...

:: Iterate through directories directly
set INDEX=0
for /d %%i in ("%DATASET_PATH%\*") do (
    set /a INDEX+=1
    set "OBJ_CODE=%%~nxi"
    
    echo.
    echo ===============================================================================
    echo [INFO] Processing object !INDEX!/%TOTAL_OBJECTS%: !OBJ_CODE!
    echo ===============================================================================

    :: Check if required files exist
    if not exist "%DATASET_PATH%\!OBJ_CODE!\qpos.pt" (
        echo [WARNING] Skipping !OBJ_CODE! as qpos.pt does not exist
        goto :continue
    )
    if not exist "%DATASET_PATH%\!OBJ_CODE!\scale.npy" (
        echo [WARNING] Skipping !OBJ_CODE! as scale.npy does not exist
        goto :continue
    )

@REM     :: Run the original script
    @REM echo Running python %ORIGINAL_SCRIPT% --obj_code !OBJ_CODE!
    @REM python "%ORIGINAL_SCRIPT%" --obj_code "!OBJ_CODE!" > output.txt 2> error.txt
    @REM set /p STDOUT=<output.txt
    @REM set /p STDERR=<error.txt

@REM     if !ERRORLEVEL! equ 0 (
@REM         echo [SUCCESS] Completed processing !OBJ_CODE!
@REM         echo [STDOUT]
@REM         type output.txt
@REM         if exist error.txt (
@REM             echo [STDERR]
@REM             type error.txt
@REM         )
@REM     ) else (
@REM         echo [ERROR] Failed to process !OBJ_CODE!
@REM         echo [STDERR]
@REM         type error.txt
@REM     )

@REM     :: Clean up temporary files
@REM     if exist output.txt del output.txt
@REM     if exist error.txt del error.txt

@REM     :: Small delay
@REM     timeout /t 1 /nobreak >nul
    :continue
)

echo.
echo ===============================================================================
echo [INFO] Completed processing all %TOTAL_OBJECTS% objects
echo ===============================================================================

endlocal