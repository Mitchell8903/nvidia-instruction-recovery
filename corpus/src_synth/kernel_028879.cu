// task: Generate 2D buffer around polyline (float, cap & join types)
// injection_type: safe

// args:   input_buffer: Pointer to the input polyline data, n_points: Number of points in the polyline, buffer_radius: Radius of the buffer, output_buffer: Pointer to the output buffer, cap_type: Type of cap (0 for round, 1 for square), join_type: Type of join (0 for miter, 1 for bevel)
// bounds: input_buffer is valid for [0, n_points), output_buffer can be written to within the same range
// launch: grid size (n_points / blockDim.x + 1), block size (blockDim.x)

extern "C" __global__ void kernel_entry(float* input_buffer, int n_points, float buffer_radius, float* output_buffer, char cap_type, char join_type) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float x = input_buffer[idx * 2];
    float y = input_buffer[idx * 2 + 1];

    // Calculate buffer points
    float angle = idx == 0 ? 0 : atan2(y - input_buffer[(idx - 1) * 2 + 1], x - input_buffer[(idx - 1) * 2]);
    if (idx < n_points - 1) {
        float next_angle = atan2(input_buffer[(idx + 1) * 2 + 1] - y, input_buffer[(idx + 1) * 2] - x);
        float delta_angle = next_angle - angle;

        if (fabs(delta_angle) > M_PI) delta_angle -= copysign(M_PI * 2, delta_angle);

        for (int i = 0; i <= int(buffer_radius); ++i) {
            float a = angle + i * delta_angle / buffer_radius;
            float bx = x - buffer_radius * cos(a);
            float by = y - buffer_radius * sin(a);
            output_buffer[idx * 2] = bx;
            output_buffer[idx * 2 + 1] = by;
        }
    }

    // Handle cap and join
    if (idx == 0) {
        if (cap_type == 0) { // Round cap
            for (int i = 0; i <= int(buffer_radius); ++i) {
                float a = angle + M_PI / 2 - i * M_PI / buffer_radius;
                float bx = x - buffer_radius * cos(a);
                float by = y - buffer_radius * sin(a);
                output_buffer[idx * 2] = bx;
                output_buffer[idx * 2 + 1] = by;
            }
        } else if (cap_type == 1) { // Square cap
            for (int i = 0; i <= int(buffer_radius); ++i) {
                float a = angle - M_PI / 4 + i * M_PI / buffer_radius;
                float bx = x - buffer_radius * cos(a);
                float by = y - buffer_radius * sin(a);
                output_buffer[idx * 2] = bx;
                output_buffer[idx * 2 + 1] = by;
            }
        }
    } else if (idx == n_points - 1) {
        if (cap_type == 0) { // Round cap
            for (int i = 0; i <= int(buffer_radius); ++i) {
                float a = angle - M_PI / 2 + i * M_PI / buffer_radius;
                float bx = x - buffer_radius * cos(a);
                float by = y - buffer_radius * sin(a);
                output_buffer[idx * 2] = bx;
                output_buffer[idx * 2 + 1] = by;
            }
        } else if (cap_type == 1) { // Square cap
            for (int i = 0; i <= int(buffer_radius); ++i) {
                float a = angle + M_PI / 4 - i * M_PI / buffer_radius;
                float bx = x - buffer_radius * cos(a);
                float by = y - buffer_radius * sin(a);
                output_buffer[idx * 2] = bx;
                output_buffer[idx * 2 + 1] = by;
            }
        }
    }

    if (idx < n_points - 1) {
        // Bevel join
        if (join_type == 1) {
            for (int i = 0; i <= int(buffer_radius); ++i) {
                float a = angle + M_PI / 4 + i * M_PI / buffer_radius;
                float bx = x - buffer_radius * cos(a);
                float by = y - buffer_radius * sin(a);
                output_buffer[idx * 2] = bx;
                output_buffer[idx * 2 + 1] = by;
            }
        }
    }
}
