// task: Generate new vehicles at entry points (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int count - number of vehicles to generate
// bounds: count > 0
// launch: grid-stride loop, dynamic shared memory for vehicle storage

__device__ void initVehicle(int* vehicle, int id) {
    __syncthreads();
    vehicle[0] = id; // ID
    vehicle[1] = 0;  // Speed
    vehicle[2] = 0;  // Position
}

extern "C" __global__ void kernel_entry(int* vehicles, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        initVehicle(&vehicles[idx * 3], idx);
    }
}
