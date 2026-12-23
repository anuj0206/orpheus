#pragma once

// Verify only for CTest, or also collect timings for the benchmark CLI.
void run_ops(const char* int8, const char* bf16, const char* fixture, bool measure);
