#pragma once
#include <stdexcept>

#define REQUIRE(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (false)

template<class Error, class F>
void expect_error(F action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception was not raised");
}
