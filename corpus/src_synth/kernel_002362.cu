// task: Perform out-of-place 1D Radix-4 IFFT for double2 data with shared memory for block-level IFFTs
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(double2* data_in, double2* data_out, int n, double2* shared_mem) {
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id >= n) return;

    shared_mem[threadIdx.x] = data_in[thread_id];
    // Removed __syncthreads() here

    // Perform radix-4 IFFT using shared memory
    for (int stride = 1; stride < n; stride *= 4) {
        int group_id = thread_id / (stride * 4);
        int offset = (threadIdx.x % (stride * 4)) / stride;
        int base_index = group_id * (stride * 4);

        double2 w0, w1, w2, w3;
        if (offset == 0) {
            w0 = make_double2(1.0, 0.0);
            w1 = make_double2(-0.5, -sqrt(3.0) / 2.0);
            w2 = make_double2(-0.5, sqrt(3.0) / 2.0);
            w3 = make_double2(1.0, 0.0);
        } else {
            double theta = 2 * M_PI * offset / (4 * stride);
            double c = cos(theta), s = sin(theta);
            w0 = make_double2(c, -s);
            w1 = make_double2(-c / 2.0 + s / 2.0, -s / 2.0 - c / 2.0);
            w2 = make_double2(-c / 2.0 - s / 2.0, s / 2.0 - c / 2.0);
            w3 = make_double2(c, s);
        }

        double2 t1 = shared_mem[base_index + stride * offset];
        double2 t2 = shared_mem[base_index + stride * (offset + stride)];
        double2 t3 = shared_mem[base_index + stride * (offset + 2 * stride)];

        shared_mem[threadIdx.x] = make_double2(
            (shared_mem[threadIdx.x].x + w0.x * t1.x + w0.y * t1.y +
             w1.x * t2.x + w1.y * t2.y +
             w2.x * t3.x + w2.y * t3.y) / 4,
            (shared_mem[threadIdx.x].y + w0.x * t1.y - w0.y * t1.x -
             w1.x * t2.y + w1.y * t2.x +
             w2.x * t3.y - w2.y * t3.x) / 4
        );

        shared_mem[base_index + stride * offset] = make_double2(
            (shared_mem[base_index + stride * offset].x + w0.x * t1.x - w0.y * t1.y +
             w1.x * t2.y + w1.y * t2.x -
             w2.x * t3.x + w2.y * t3.y) / 4,
            (shared_mem[base_index + stride * offset].y + w0.x * t1.y - w0.y * t1.x +
             w1.x * t2.y + w1.y * t2.x -
             w2.x * t3.x + w2.y * t3.y) / 4
        );

        shared_mem[base_index + stride * (offset + stride)] = make_double2(
            (shared_mem[base_index + stride * (offset + stride)].x + w0.x * t1.x - w0.y * t1.y -
             w1.x * t2.y + w1.y * t2.x -
             w2.x * t3.x + w2.y * t3.y) / 4,
            (shared_mem[base_index + stride * (offset + stride)].y + w0.x * t1.y - w0.y * t1.x +
             w1.x * t2.y + w1.y * t2.x -
             w2.x * t3.x + w2.y * t3.y) / 4
        );

        shared_mem[base_index + stride * (offset + 2 * stride)] = make_double2(
            (shared_mem[base_index + stride * (offset + 2 * stride)].x + w0.x * t1.x - w0.y * t1.y -
             w1.x * t2.y + w1.y * t2.x -
             w2.x * t3.x + w2.y * t3.y) / 4,
            (shared_mem[base_index + stride * (offset + 2 * stride)].y + w0.x * t1.y - w0.y * t1.x +
             w1.x * t2.y + w1.y * t2.x -
             w2.x * t3.x + w2.y * t3.y) / 4
        );

        __syncthreads();
    }

    data_out[thread_id] = shared_mem[threadIdx.x];
}
