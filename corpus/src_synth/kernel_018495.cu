// task: Create a sparse representation of RoIs from dense detections (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* detections,  // args: pointer to dense detection array
    int* rois,              // args: output sparse RoI array
    int* counts,            // args: count of valid RoIs per thread block
    const int num_detections,   // bounds: number of detections
    const int max_rois,         // bounds: maximum number of RoIs to store
    const int detections_per_block)  // bounds: number of detections processed per block
{
    __shared__ int shared_counts[256];
    
    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid < max_rois) {
        shared_counts[tid] = 0;
    }
    // Removed the first __syncthreads()
    
    int global_detection_index = bid * detections_per_block + tid;
    
    if (global_detection_index < num_detections) {
        int detection = detections[global_detection_index];
        
        // Example RoI extraction logic
        if (detection > 0) {
            rois[bid * max_rois + shared_counts[tid]] = detection;
            atomicAdd(&shared_counts[bid], 1);
        }
    }
    
    __syncthreads();
    
    if (tid < 256) {
        counts[bid] = shared_counts[tid];
    }
}
