// task: Batched vector element-wise min (C_b[i]=min(A_b[i],B_b[i])) for half
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* A_b, float* B_b) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    A_b[idx] = min(A_b[idx], B_b[idx]);
}
