# Live transcription in the terminal

Open PowerShell in the project root after following the [build instructions](development.md) and [preparing the model](model-format.md). The launcher selects the Release executable and local INT8 model. Use a terminal with ANSI support for the dashboard.

## First take

~~~powershell
.\orpheus.cmd live --list-devices
.\orpheus.cmd live -o "take.mid" --save-wav "take.wav"
~~~

The second command uses the system microphone. Use `--device 0` or another listed index to select a specific input. The device list can change after plugging in a new microphone. If the microphone cannot open, check Windows microphone access for desktop apps.

Wait for the dashboard before playing. Check that the meter responds to the piano. If it regularly shows **CLIP**, lower the microphone gain. Press **Q** or **Enter** on Windows, or **Ctrl+C**, to end the take and start the optional export. Wait for the export message before closing the terminal.

| What you want | Command |
| --- | --- |
| Preview without writing a file | `.\orpheus.cmd live` |
| Pick a microphone and export refined MIDI | `.\orpheus.cmd live --device 0 -o practice.mid` |
| Keep only the captured audio | `.\orpheus.cmd live --save-wav practice.wav` |
| Run for 30 seconds | `.\orpheus.cmd live --duration 30` |
| Watch a recording at its original pace | `.\orpheus.cmd live --replay practice.wav` |
| Compare a longer lookahead | `.\orpheus.cmd live --replay practice.wav --lookahead 150` |
| Save a text log of provisional events | `.\orpheus.cmd live --events > preview.txt` |

`--replay` supports the [offline input formats](m7.md) and never opens a microphone. It processes the recording without playing sound. `--duration` limits either source in whole seconds. Existing files require `--force`. Input and model paths are protected. See `.\orpheus.cmd live --help` for all options.

## Reading the preview

- The dashboard shows input peak in dBFS, elapsed audio, active notes and velocities, pedal, the latest event, and inference time. It shows up to ten active notes with a count of any additional ones. An attack increments the note count, including repeated strikes.
- The event log uses seconds on the recording clock. ON is a note attack, END is its sustained ending, and PEDAL is a predicted transition. Bracketed reasons identify inferred closures. Redirected stdout selects this log automatically. Status and summary messages use stderr.
- The engine aims to refresh every 50 ms. The default 100 ms lookahead gives the model some future audio. The inference number measures just the decoder request including audio preprocessing. Player-to-display delay also includes capture, the wait for an update, lookahead, scheduling and rendering. The [M8.2 measurements](../benchmarks/native/m82.md) used recorded inputs and a different startup history. Physical microphone latency is unmeasured.
- A merged update covers several adjacent intervals when the microphone consumer falls behind. A repetition or context stop can yield an incomplete preview. Later notes and pedal changes can be inaccurate, especially during dense playing. Preview events are provisional. This version refines the entire take after stopping when MIDI is requested.

## Audio and export

The microphone callback writes mono samples into a bounded queue. The consumer applies the same sinc resampler as file input, builds 16 kHz windows and runs CUDA. A queue overflow interrupts the take with an error to avoid silently shifting the recording clock. Device sample rates from 16 to 96 kHz are supported.

Orpheus fills missing history with silence at startup. It keeps ten seconds of rolling history, carries held notes and pedal across shifts, and flushes the final partial interval at stop. The preview uses compensated Tensor Core attention for the encoder and prompt cross-attention on supported GPUs, plus [requested-end stopping](../benchmarks/native/m82.md) every four choices. On the RTX 4050 Laptop GPU, [prompt self-attention](../benchmarks/native/m83.md) also uses compensated attention during preview and ordered tiling during offline MIDI refinement.

Preview-only sessions retain bounded audio history. With either output option, the process holds the take in memory until stop (about 3.84 MB of sample data per minute). No raw recording is written unless you request `--save-wav`. The WAV contains the 16 kHz mono float samples fed to the model and is written before MIDI refinement. It is subject to the 32-bit RIFF size limit. Closing the process abruptly can lose the in-memory take.

`-o` starts a separate offline pass after the preview decoder is released. If the decoder keeps repeating in the final window, Orpheus can retry with five seconds of prior audio. If a gap remains, Orpheus retries with centered windows. An incomplete transcription prevents MIDI export. For important takes, request a WAV so you can retry transcription later. The MIDI contains sustained note durations. The terminal reports pedal predictions separately.

## Verification

The capture test uses miniaudio's silent backend. It exercises the callback and resampling without opening the system input. CPU tests cover queue wrap and overflow, history shifts, held state, partial tails, duplicate events and dashboard counters. To include a real GPU replay in CTest, point the build at a local recording of at least one second and the prepared INT8 model.

~~~powershell
cmake --preset release "-DORPHEUS_LIVE_FIXTURE:FILEPATH=$PWD/practice.wav" "-DORPHEUS_INT8_MODEL:FILEPATH=$PWD/build/piano-int8.safetensors"
cmake --build --preset release
ctest --preset release -R "^(capture|live|live_help|live_replay)$" --output-on-failure
~~~

The optional CLI test captures the first second into the ignored build tree, checks WAV length, compares refined MIDI byte for byte against the same offline schedule, and checks input and overwrite errors. It never uses a microphone.
