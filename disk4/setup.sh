export ISAACSIM_PATH="$(pwd)/isaacsim"
export ISAACSIM_PYTHON_EXE="${ISAACSIM_PATH}/python.sh"
echo "ISAACSIM_PATH: $ISAACSIM_PATH"
echo "ISAACSIM_PYTHON_EXE: $ISAACSIM_PYTHON_EXE"

cd IsaacLab
ln -s ${ISAACSIM_PATH} _isaac_sim
echo "Linked isaacsim to IsaacLab/_isaac_sim"
cd ..