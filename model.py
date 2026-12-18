"""
Flash Attention in CUDA from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - vector_add
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

# Step 2 - scale_array
__global__ void scale_array(float* a, float scalar, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n){
        a[i] = scalar * a[i];
    }
}

# Step 3 - elementwise_exp
__global__ void elementwise_exp(float* a, int n) {
   int i = blockIdx.x * blockDim.x + threadIdx.x; 

   if (i < n) {
    a[i] = expf(a[i]);
   }

}

# Step 4 - row_max
__global__ void row_max(const float* matrix, float* out, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;

    if (r < rows) {
        float maximum = matrix[r * cols];

        for (int c = 1; c < cols; c++) {
            maximum = fmaxf(maximum, matrix[r * cols + c]);
        }

        out[r] = maximum;
    }
}

# Step 5 - row_sum
__global__ void row_sum(const float* matrix, float* out, int rows, int cols) {
    __shared__ float temp[256];

    int r = blockIdx.x;
    int t = threadIdx.x;

    float sum = 0.0f;

    for (int c = t; c < cols; c += blockDim.x) {
        sum += matrix[r * cols + c];
    }

    temp[t] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            temp[t] += temp[t + stride];
        }
        __syncthreads();
    }

    if (t == 0) {
        out[r] = temp[0];
    }
}

# Step 6 - dot_product
__device__ float dot_product(const float* a, const float* b, int n) {
    float sum = 0.0f;

    for(int i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }

    return sum;
}

# Step 7 - matmul
__global__ void matmul(const float* a, const float* b, float* c, int m, int k, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y; 
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f; 

        for(int p = 0; p < k; p++) {
            sum += a[row * k + p] * b[p * n + col];
        }

        c[row * n + col] = sum;
    }
}

# Step 8 - transpose
__global__ void transpose(const float* in, float* out, int rows, int cols) {
    // TODO: write out[c*rows + r] = in[r*cols + c]
    int row = blockIdx.y * blockDim.y + threadIdx.y; 
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        out[col * rows + row] = in[row * cols + col];
    }
}

# Step 9 - qk_scores
__global__ void qk_scores(const float* q, const float* k, float* scores, int seq_len, int head_dim) {
    int row = blockIdx.y  * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x; 

    if (row < seq_len && col < seq_len) {
        scores[row * seq_len + col]= dot_product(&q[row * head_dim], &k[col * head_dim], head_dim)/sqrtf(head_dim);
    }
}

# Step 10 - softmax_rows
__global__ void softmax_rows(float* matrix, int rows, int cols) {
    __shared__ float temp[256];

    int r = blockIdx.x;
    int t = threadIdx.x;

    float maximum = -INFINITY;

    for (int c = t; c < cols; c += blockDim.x) {
        maximum = fmaxf(maximum, matrix[r * cols + c]);
    }

    temp[t] = maximum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            temp[t] = fmaxf(temp[t], temp[t + stride]);
        }
        __syncthreads();
    }

    float row_maximum = temp[0];
    __syncthreads();

    float sum = 0.0f; 
    
    for (int c = t; c < cols; c += blockDim.x) {
        matrix[r * cols + c] = expf(matrix[r * cols + c] - row_maximum);
        sum += matrix[r * cols + c];
    }

    temp[t] = sum; 
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            temp[t] += temp[t + stride];
        }
        __syncthreads();
    }

    for (int c = t; c < cols; c += blockDim.x) {
        matrix[r * cols + c] /= temp[0];
    }
}

# Step 11 - pv_matmul
__global__ void pv_matmul(const float* p, const float* v, float* out, int seq_len, int head_dim) {
    int row = blockIdx.y * blockDim.y + threadIdx.y; 
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < seq_len && col < head_dim) {
        float sum = 0.0f; 

        for (int j = 0; j < seq_len; j++) {
            sum += p[row * seq_len + j] * v[j * head_dim + col];
        }

        out[row * head_dim + col] = sum;
    }
}

# Step 12 - naive_attention
void naive_attention(const float* d_q, const float* d_k, const float* d_v, float* d_out, int seq_len, int head_dim) {
    float* scratch;
    cudaMalloc(&scratch, seq_len * seq_len * sizeof(float));

    dim3 threads(16, 16);
    dim3 blocks((seq_len + threads.x - 1) / threads.x, (seq_len + threads.y - 1) / threads.y);
    qk_scores<<<blocks, threads>>>(d_q, d_k, scratch, seq_len, head_dim);

    int softmax_threads = 256;
    int softmax_blocks = seq_len; 
    softmax_rows<<<softmax_blocks, softmax_threads>>>(scratch, seq_len, seq_len);

    dim3 pv_threads(16, 16);
    dim3 pv_blocks((head_dim + threads.x - 1) / threads.x, (seq_len + threads.y - 1) / threads.y);
    pv_matmul<<<pv_blocks, pv_threads>>>(scratch, d_v, d_out, seq_len, head_dim);

    cudaFree(scratch);
}

# Step 13 - online_max
__device__ float online_max(float old_max, float new_val) {
    // TODO: return the running max of old_max and new_val
    return fmaxf(old_max, new_val);
}

# Step 14 - correction_factor
__device__ float correction_factor(float old_max, float new_max) {
    // TODO: return the scalar used to rescale running statistics
    return expf(old_max - new_max);
}

# Step 15 - update_running_sum
__device__ float update_running_sum(float old_sum, float correction, float block_sum) {
    // TODO: combine the rescaled old sum with the new block sum
    return old_sum * correction + block_sum;
}

# Step 16 - rescale_output
__device__ void rescale_output(float* out_row, int head_dim, float correction) {
    // TODO: multiply each of the head_dim entries of out_row by correction in place
    for(int col =0 ; col < head_dim; col++) {
        out_row[col] *= correction;
    }
}

# Step 17 - load_tile
__device__ void load_tile(const float* src, float* shared_dst,
                          int src_row_start, int src_col_start,
                          int src_rows, int src_cols,
                          int tile_rows, int tile_cols,
                          int thread_id, int num_threads) {
    int total_elements = tile_rows * tile_cols;
    for(int tile_idx = thread_id; tile_idx < total_elements; tile_idx += num_threads) {
        int tile_row = tile_idx / tile_cols; 
        int tile_col = tile_idx % tile_cols;

        int src_row = src_row_start + tile_row;
        int src_col = src_col_start + tile_col;

        if (src_row >= 0 && src_row < src_rows && src_col >= 0 && src_col < src_cols) {
            shared_dst[tile_idx] = src[src_row * src_cols + src_col];
        }
        else {
            shared_dst[tile_idx] = 0.0f;
        }
    }
}

# Step 18 - tile_scores
__device__ void tile_scores(const float* q_tile, const float* k_tile, float* s_tile,
                            int tile_q, int tile_k, int head_dim, float scale,
                            int thread_id, int num_threads) {
    int total_elements = tile_q * tile_k;
    for (int tile_idx = thread_id; tile_idx < total_elements; tile_idx += num_threads) {
        int tile_row = tile_idx / tile_k; 
        int tile_col = tile_idx % tile_k; 

        float sum = 0.0f;
        for (int offset = 0; offset < head_dim; offset++) {
            sum += q_tile[tile_row * head_dim + offset] * k_tile[tile_col * head_dim + offset];
        }
        
        s_tile[tile_row * tile_k + tile_col] = scale * sum;
    } 
}

# Step 19 - tile_rowmax
__device__ void tile_rowmax(const float* s_tile, float* row_max_out, int tile_q, int tile_k, int thread_id, int num_threads) {
    for (int row_idx = thread_id; row_idx < tile_q; row_idx += num_threads){
        float maximum = -INFINITY;
        for (int offset = 0; offset < tile_k; offset++) {
            maximum = fmaxf(maximum, s_tile[row_idx * tile_k + offset]);
        }
        row_max_out[row_idx] = maximum;
    }
}

# Step 20 - tile_exp
__device__ void tile_exp(float* s_tile, const float* row_max,
                         int tile_q, int tile_k,
                         int thread_id, int num_threads) {
    // TODO: for each (r, c) in the tile, set s_tile[r*tile_k+c] = expf(s_tile[r*tile_k+c] - row_max[r])
    for (int thread_idx = thread_id; thread_idx < tile_q * tile_k; thread_idx += num_threads) {
        int tile_row = thread_idx / tile_k;
        s_tile[thread_idx] -= row_max[tile_row];
        s_tile[thread_idx] = expf(s_tile[thread_idx]);
    }
}

# Step 21 - tile_rowsum
__device__ void tile_rowsum(const float* p_tile, float* row_sum_out,
                            int tile_q, int tile_k,
                            int thread_id, int num_threads) {
    // TODO: cooperatively fill row_sum_out[r] with the sum of p_tile row r
    for (int row_idx = thread_id; row_idx < tile_q; row_idx += num_threads){
        float rowsum = 0.0f;
        for (int offset = 0; offset < tile_k; offset++) {
            rowsum += p_tile[row_idx * tile_k + offset];
        }
        row_sum_out[row_idx] = rowsum;
    }
}

# Step 22 - accumulate_pv
__device__ void accumulate_pv(const float* p_tile, const float* v_tile, float* out_acc, int tile_q, int tile_k, int head_dim, int thread_id, int num_threads) {
    // TODO: cooperatively add P_tile * V_tile into out_acc
    for(int thread_idx = thread_id; thread_idx < tile_q * head_dim; thread_idx += num_threads) {
        int tile_row = thread_idx / head_dim;
        int tile_col = thread_idx % head_dim;
        float sum = 0.0f;

        for (int offset = 0; offset < tile_k; offset++) {
            sum += p_tile[tile_row * tile_k + offset] * v_tile[offset * head_dim + tile_col];
        }
        out_acc[thread_idx] += sum;
    }
}

# Step 23 - flash_attention_kernel
__global__ void flash_attention_kernel(const float* q, const float* k, const float* v,
                                       float* out, int seq_len, int head_dim,
                                       int tile_q, int tile_k, float scale) {
    // Variables passed into the device methods 
    int q_row_start = blockIdx.x * tile_q;
    int thread_id = threadIdx.x;
    int num_threads = blockDim.x;

    // Declare all shared memory in SRAM
    extern __shared__ float shared_mem[];
    float* q_tile = shared_mem;
    float* k_tile = q_tile + tile_q * head_dim; 
    float* v_tile = k_tile + tile_k * head_dim;
    float* s_tile = v_tile + tile_k * head_dim; 
    float* out_acc = s_tile + tile_q * tile_k; 
    float* running_max = out_acc + tile_q * head_dim;
    float* running_sum = running_max + tile_q; 
    float* row_stats = running_sum + tile_q;
    
    // Load the q tile
    load_tile(q, q_tile, q_row_start, 0, seq_len, head_dim, tile_q, head_dim, thread_id, num_threads);

    // Declare variables used in KV loop 
    for (int row = thread_id; row < tile_q; row += num_threads) {
        running_max[row] = -INFINITY;
        running_sum[row] = 0.0f;
    }
    for (int thread_idx = thread_id; thread_idx < tile_q * head_dim; thread_idx += num_threads) {
        out_acc[thread_idx] = 0.0f;
    }
    __syncthreads();

    // KV Loop where we stream through all K and V tiles 
    for (int k_row_start = 0; k_row_start < seq_len; k_row_start += tile_k) {
        load_tile(k, k_tile, k_row_start, 0, seq_len, head_dim, tile_k, head_dim, thread_id, num_threads);
        load_tile(v, v_tile, k_row_start, 0, seq_len, head_dim, tile_k, head_dim, thread_id, num_threads);
        __syncthreads();

        tile_scores(q_tile, k_tile, s_tile, tile_q, tile_k, head_dim, scale, thread_id, num_threads);
        __syncthreads();

        // Zero out inacessible values beyond seq_len
        for (int thread_idx = thread_id; thread_idx < tile_q * tile_k; thread_idx += num_threads) {
            int tile_col = thread_idx % tile_k;

            if (k_row_start + tile_col >= seq_len) {
                s_tile[thread_idx] = -INFINITY;
            }
        }
        __syncthreads();

        tile_rowmax(s_tile, row_stats, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        for (int row = thread_id; row < tile_q; row += num_threads) {
            float new_max = online_max(running_max[row], row_stats[row]);
            float correction = correction_factor(running_max[row], new_max);

            rescale_output(out_acc + row * head_dim, head_dim, correction);
            running_sum[row] = update_running_sum(running_sum[row], correction, 0.0f);
            running_max[row] = new_max;
        }
        __syncthreads();

        tile_exp(s_tile, running_max, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        tile_rowsum(s_tile, row_stats, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        for (int row = thread_id; row < tile_q; row += num_threads) {
            running_sum[row] = update_running_sum(running_sum[row], 1.0f, row_stats[row]);
        }
        __syncthreads();

        accumulate_pv(s_tile, v_tile, out_acc, tile_q, tile_k, head_dim, thread_id, num_threads);
        __syncthreads();
    }

    // Normalization & write to main memory
    for (int thread_idx = thread_id; thread_idx < tile_q * head_dim; thread_idx += num_threads) {
        int tile_row = thread_idx / head_dim;
        int tile_col = thread_idx % head_dim;

        int global_row = q_row_start + tile_row;
        if (global_row < seq_len) {
            out[global_row * head_dim + tile_col] = out_acc[thread_idx]/running_sum[tile_row];
        }
    }
    __syncthreads();
}

# Step 24 - flash_attention_launcher
void flash_attention_launcher(const float* d_q, const float* d_k, const float* d_v,
                              float* d_out, int seq_len, int head_dim,
                              int tile_q, int tile_k) {
    float scale = 1.0f/sqrtf(head_dim);
    int num_blocks = (seq_len + tile_q - 1)/ tile_q;
    int num_threads = 128; 
    size_t shared_mem_bytes = (2 * tile_q * head_dim + 2 * tile_k * head_dim + tile_q * tile_k + tile_q * head_dim + 3 * tile_q) * sizeof(float);
    flash_attention_kernel<<<num_blocks, num_threads, shared_mem_bytes>>>(d_q, d_k, d_v, d_out, seq_len, head_dim, tile_q, tile_k, scale);
}

# Step 25 - causal_mask
__device__ void causal_mask(float* s_tile, int q_row_start, int k_col_start,
                            int tile_q, int tile_k, int thread_id, int num_threads) {
    for (int thread_idx = thread_id; thread_idx < tile_q * tile_k; thread_idx += num_threads) {
        int tile_row = thread_idx / tile_k;
        int tile_col = thread_idx % tile_k;

        if (q_row_start + tile_row < k_col_start + tile_col) {
            s_tile[tile_row * tile_k + tile_col] = -INFINITY;
        }
    }
}

# Step 26 - flash_attention_causal_kernel
__global__ void flash_attention_causal_kernel(const float* q, const float* k, const float* v,
                                                float* out, int seq_len, int head_dim,
                                                int tile_q, int tile_k, float scale) {
    // Variables passed into the device methods 
    int q_row_start = blockIdx.x * tile_q;
    int thread_id = threadIdx.x;
    int num_threads = blockDim.x;

    // Declare all shared memory in SRAM
    extern __shared__ float shared_mem[];
    float* q_tile = shared_mem;
    float* k_tile = q_tile + tile_q * head_dim; 
    float* v_tile = k_tile + tile_k * head_dim;
    float* s_tile = v_tile + tile_k * head_dim; 
    float* out_acc = s_tile + tile_q * tile_k; 
    float* running_max = out_acc + tile_q * head_dim;
    float* running_sum = running_max + tile_q; 
    float* row_stats = running_sum + tile_q;
    
    // Load the q tile
    load_tile(q, q_tile, q_row_start, 0, seq_len, head_dim, tile_q, head_dim, thread_id, num_threads);

    // Declare variables used in KV loop 
    for (int row = thread_id; row < tile_q; row += num_threads) {
        running_max[row] = -INFINITY;
        running_sum[row] = 0.0f;
    }
    for (int thread_idx = thread_id; thread_idx < tile_q * head_dim; thread_idx += num_threads) {
        out_acc[thread_idx] = 0.0f;
    }
    __syncthreads();

    // KV Loop where we stream through all K and V tiles 
    for (int k_row_start = 0; k_row_start < seq_len && k_row_start < q_row_start + tile_q; k_row_start += tile_k) {
        load_tile(k, k_tile, k_row_start, 0, seq_len, head_dim, tile_k, head_dim, thread_id, num_threads);
        load_tile(v, v_tile, k_row_start, 0, seq_len, head_dim, tile_k, head_dim, thread_id, num_threads);
        __syncthreads();

        tile_scores(q_tile, k_tile, s_tile, tile_q, tile_k, head_dim, scale, thread_id, num_threads);
        __syncthreads();

        // Zero out inacessible values beyond seq_len
        for (int thread_idx = thread_id; thread_idx < tile_q * tile_k; thread_idx += num_threads) {
            int tile_col = thread_idx % tile_k;

            if (k_row_start + tile_col >= seq_len) {
                s_tile[thread_idx] = -INFINITY;
            }
        }
        __syncthreads();

        // Call causal mask so queries cant attend to future keys 
        causal_mask(s_tile, q_row_start, k_row_start, tile_q, tile_k, thread_id, num_threads);

        tile_rowmax(s_tile, row_stats, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        for (int row = thread_id; row < tile_q; row += num_threads) {
            float new_max = online_max(running_max[row], row_stats[row]);
            float correction = correction_factor(running_max[row], new_max);

            rescale_output(out_acc + row * head_dim, head_dim, correction);
            running_sum[row] = update_running_sum(running_sum[row], correction, 0.0f);
            running_max[row] = new_max;
        }
        __syncthreads();

        tile_exp(s_tile, running_max, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        tile_rowsum(s_tile, row_stats, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        for (int row = thread_id; row < tile_q; row += num_threads) {
            running_sum[row] = update_running_sum(running_sum[row], 1.0f, row_stats[row]);
        }
        __syncthreads();

        accumulate_pv(s_tile, v_tile, out_acc, tile_q, tile_k, head_dim, thread_id, num_threads);
        __syncthreads();
    }

    // Normalization & write to main memory
    for (int thread_idx = thread_id; thread_idx < tile_q * head_dim; thread_idx += num_threads) {
        int tile_row = thread_idx / head_dim;
        int tile_col = thread_idx % head_dim;

        int global_row = q_row_start + tile_row;
        if (global_row < seq_len) {
            out[global_row * head_dim + tile_col] = out_acc[thread_idx]/running_sum[tile_row];
        }
    }
    __syncthreads();
}

