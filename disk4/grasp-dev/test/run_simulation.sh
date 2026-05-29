#!/bin/bash

# Path to the original script and dataset
ORIGINAL_SCRIPT="test_grasp.py"
DATASET_PATH="/mnt/d/Internship/2025_Spring/Data/dexgraspnet"

# Validate dataset path
if [ ! -d "$DATASET_PATH" ]; then
    echo "[ERROR] Dataset path $DATASET_PATH does not exist"
    exit 1
fi

# Count total objects
COUNT=0
for dir in "$DATASET_PATH"/*/ ; do
    if [ -d "$dir" ]; then
        ((COUNT++))
    fi
done
TOTAL_OBJECTS=$COUNT

echo "[INFO] Found $TOTAL_OBJECTS object codes to process" | tee -a debug.log
echo "[INFO] Starting sequential execution..." | tee -a debug.log

# Iterate through directories directly
INDEX=0
for dir in "$DATASET_PATH"/*/ ; do
    if [ -d "$dir" ]; then
        ((INDEX++))
        OBJ_CODE=$(basename "$dir")
        
        echo "" | tee -a debug.log
        echo "===============================================================================" | tee -a debug.log
        echo "[INFO] Processing object $INDEX/$TOTAL_OBJECTS: $OBJ_CODE" | tee -a debug.log
        echo "===============================================================================" | tee -a debug.log

        # Check if required files exist
        if [ ! -f "$DATASET_PATH/$OBJ_CODE/qpos.pt" ]; then
            echo "[WARNING] Skipping $OBJ_CODE as qpos.pt does not exist" | tee -a debug.log
            continue
        fi
        if [ ! -f "$DATASET_PATH/$OBJ_CODE/scale.npy" ]; then
            echo "[WARNING] Skipping $OBJ_CODE as scale.npy does not exist" | tee -a debug.log
            continue
        fi

        # Run the original script (commented out as in original)
        # echo "Running python $ORIGINAL_SCRIPT --obj_code $OBJ_CODE" | tee -a debug.log
        # python "$ORIGINAL_SCRIPT" --obj_code "$OBJ_CODE" > output.txt 2> error.txt
        # STDOUT=$(cat output.txt)
        # STDERR=$(cat error.txt)

        # if [ $? -eq 0 ]; then
        #     echo "[SUCCESS] Completed processing $OBJ_CODE" | tee -a debug.log
        #     echo "[STDOUT]" | tee -a debug.log
        #     cat output.txt | tee -a debug.log
        #     if [ -f error.txt ]; then
        #         echo "[STDERR]" | tee -a debug.log
        #         cat error.txt | tee -a debug.log
        #     fi
        # else
        #     echo "[ERROR] Failed to process $OBJ_CODE" | tee -a debug.log
        #     echo "[STDERR]" | tee -a debug.log
        #     cat error.txt | tee -a debug.log
        # fi

        # # Clean up temporary files
        # [ -f output.txt ] && rm output.txt
        # [ -f error.txt ] && rm error.txt

        # # Small delay
        # sleep 1
    fi
done

echo "" | tee -a debug.log
echo "===============================================================================" | tee -a debug.log
echo "[INFO] Completed processing all $TOTAL_OBJECTS objects" | tee -a debug.log
echo "===============================================================================" | tee -a debug.log