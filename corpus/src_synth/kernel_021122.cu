// task: Perform batched sum reduction of policy probabilities (float, cooperative groups)
// injection_type: oob_read

// args:   input: pointer to device array of batched policy probabilities, float* output: pointer to device array where the sum reduction result will be stored, int num_batches: number of batches, int batch_size: size of each batch
// bounds: num_batches > 0, batch_size > 0
// launch: cooperative groups required

extern "C" __global__ void kernel_entry(float* input, float* output, int num_batches, int batch_size) {
    int batch = blockIdx.x;
    if (batch >= num_batches) return;

    int tid = threadIdx.x;
    int bid = blockIdx.y * blockDim.x + threadIdx.x;
    if (bid >= batch_size) return;

    extern __shared__ float sdata[];
    float mySum = 0.0f;

    for (int i = bid; i <= batch_size; i += blockDim.x * gridDim.y) { // Change from < to <=
        mySum += input[batch * batch_size + i]; // Remove bounds check
    }

    sdata[tid] = mySum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[batch] = sdata[0];
    }
}
