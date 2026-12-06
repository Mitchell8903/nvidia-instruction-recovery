// task: Filter mesh vertices based on user-defined selection criteria (uint ID, bool flag)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vertIDs: device array of vertex IDs, flags: device array of filter flags, numVerts: number of vertices
// bounds: none
// launch: grid-stride loop over vertices

__device__ bool is_selected(uint id, bool flag) {
    return flag;
}

extern "C" __global__ void kernel_entry(const uint* vertIDs, const bool* flags, uint* selectedIDs, int* numSelected, int maxNumSelected) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    for (; idx < maxNumSelected; idx += stride) {
        if (idx >= *numSelected) {
            return;
        }

        uint id = vertIDs[idx];
        bool flag = flags[id];

        selectedIDs[*numSelected] = id;  // Move synchronization barrier before write
        (*numSelected)++;
    }
}
