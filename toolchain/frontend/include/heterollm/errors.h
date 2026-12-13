/**
 * @file errors.h
 * @brief Exceptions raised by type, format and location checking.
 */
#ifndef HETEROLLM_ERRORS_H_
#define HETEROLLM_ERRORS_H_

#include <stdexcept>
#include <string>

namespace heterollm {

/// Base class of all HeteroLLM errors.
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Element type or semantic type mismatch detected at runtime (e.g. Python boundary).
struct TypeError : Error {
    using Error::Error;
};

/// Data-dependent constraint violated (raised by check_format).
struct FormatError : Error {
    using Error::Error;
};

/// A stage or plan consumes data that is not resident on the stage's device.
struct LocationError : Error {
    using Error::Error;
};

/// No kernel exists for the requested device.
struct NotImplementedError : Error {
    using Error::Error;
};

}  // namespace heterollm

#endif  // HETEROLLM_ERRORS_H_
