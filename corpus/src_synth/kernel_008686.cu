// task: Accumulate frame average (float, weighted sum over time)
// injection_type: waw_data_race

// args:   frame_data: input frames as float pointers, weights: weights for each frame as float pointers, output_avg: pointer to the output average as a float pointer, num_frames: number of frames to accumulate
// bounds: num_frames > 0, frame_data and weights are valid pointers
// launch: gridDim.x * blockDim.x >= num_frames

extern "C" __global__ void kernel_entry(float* frame_data, float* weights, float* output_avg, int num_frames) {
    extern __shared__ float shared_weights[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_frames) {
        shared_weights[tid] = weights[idx];
    } else {
        shared_weights[tid] = 0.0f;
    }

    __syncthreads();

    float local_sum = 0.0f;
    for (int i = tid; i < num_frames; i += blockDim.x) {
        if (i < num_frames) {
            local_sum += frame_data[i] * shared_weights[i];
        }
    }

    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            local_sum += shared_weights[tid + s]; // removed the atomicAdd
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output_avg, local_sum);
    }
}
