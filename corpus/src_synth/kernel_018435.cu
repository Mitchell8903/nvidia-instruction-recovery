// task: Group Normalization (float, 8 groups)
// injection_type: divergent_thread

// args:   data: input data, shape [channels, height, width], float*
// bounds: channels is a multiple of 8, height and width are at least 1
// launch: gridDim.x = (height + 31) / 32 * width; blockDim.x = 256
extern "C" __global__ void kernel_entry(float* data, int channels, int height, int width) {
    const int group_size = channels / 8;
    const int thread_id = threadIdx.x % 32;
    const int block_id = blockIdx.x;
    const long long global_id = (long long)block_id * blockDim.x + threadIdx.x;

    __shared__ float shared_group_mean[8];
    __shared__ float shared_group_var[8];

    if (global_id < height * width) {
        float group_sum = 0.0f;
        for (int c = 0; c < channels; c += 8) {
            long long channel_offset = global_id * channels + c;
            for (int i = thread_id; i < 32; i++) {
                shared_group_mean[i] = 0.0f;
                shared_group_var[i] = 0.0f;
            }
            __syncthreads();

            int group_index = channel_offset / channels;
            if (group_index < group_size) {
                for (int h = 0; h < height; ++h) {
                    float value = data[channel_offset + h * width];
                    shared_group_mean[group_index] += value;
                }
            }

            // Injected barrier-divergence bug
            if (thread_id < 16) { __syncthreads(); } // Only threads with tid < 16 will reach the barrier

            for (int i = 32 - 1; i > 0; i >>= 1) {
                if (thread_id < i) {
                    shared_group_mean[thread_id] += shared_group_mean[thread_id + i];
                }
                __syncthreads();
            }

            if (thread_id == 0) {
                group_sum = shared_group_mean[0];
            }
            __syncthreads();

            if (group_index < group_size) {
                for (int h = 0; h < height; ++h) {
                    float value = data[channel_offset + h * width];
                    float mean_diff = value - group_sum / height;
                    shared_group_var[group_index] += mean_diff * mean_diff;
                }
            }

            // Injected barrier-divergence bug
            if (thread_id < 16) { __syncthreads(); } // Only threads with tid < 16 will reach the barrier

            for (int i = 32 - 1; i > 0; i >>= 1) {
                if (thread_id < i) {
                    shared_group_var[thread_id] += shared_group_var[thread_id + i];
                }
                __syncthreads();
            }

            if (thread_id == 0) {
                shared_group_var[0] = sqrtf(shared_group_var[0] / height);
                float epsilon = 1e-5f;
                shared_group_var[0] = 1.0f / (shared_group_var[0] + epsilon);
            }
            __syncthreads();

            if (group_index < group_size) {
                for (int h = 0; h < height; ++h) {
                    float value = data[channel_offset + h * width];
                    float mean_diff = value - group_sum / height;
                    data[channel_offset + h * width] = (mean_diff * shared_group_var[0]);
                }
            }
        }
    }
}
