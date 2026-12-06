// task: Record agent genetic traits for evolution (int8)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   trait_data: pointer to agent traits in global memory
// bounds: each thread writes its own data without shared access
// launch: one block per agent, threads=1

extern "C" __global__ void kernel_entry(int8_t* trait_data) {
    const int tid = threadIdx.x;
    if (tid < blockDim.x && tid < gridDim.x) {
        // Write agent traits for evolution
        int8_t traits[4];  // Example: four traits per agent
        traits[0] = static_cast<int8_t>(tid);  // Example trait value
        traits[1] = static_cast<int8_t>(tid * 2);
        traits[2] = static_cast<int8_t>(tid * 3);
        traits[3] = static_cast<int8_t>(tid * 4);

        // Store traits in global memory
        for (int i = 0; i < 4; ++i) {
            trait_data[tid * 4 + i] = traits[i];  // WAW race introduced here
        }
    }
}
