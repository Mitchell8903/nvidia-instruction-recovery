// task: Full Waveform Inversion (FWI) gradient computation from forward/adjoint fields, single precision
// injection_type: divergent_thread

// args:   forward_fields: pointer to forward wavefield data (float*)
//         adjoint_fields: pointer to adjoint wavefield data (float*)
//         model_params:   pointer to model parameters (float*)
//         gradient_out:   pointer to output gradient (float*)
// bounds: 1 <= nx, ny, nz <= 1024
// launch: <dim3> kernel_entry<<<num_blocks, threads_per_block>>>(forward_fields, adjoint_fields, model_params, gradient_out, nx, ny, nz);

extern "C" __global__ void kernel_entry(float* forward_fields, float* adjoint_fields, float* model_params, float* gradient_out, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    long long i = idx / (ny * nz);
    long long j = (idx / nz) % ny;
    long long k = idx % nz;

    float forward_value = forward_fields[idx];
    float adjoint_value = adjoint_fields[idx];
    float model_param = model_params[idx];

    // Simple gradient computation for demonstration
    float gradient = forward_value * adjoint_value * model_param;

    // Introduce barrier divergence
    if (threadIdx.x < 256) { __syncthreads(); }

    // Write the result to the output gradient array
    gradient_out[idx] = gradient;
}
