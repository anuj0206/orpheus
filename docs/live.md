# Live transcription in the terminal

Open PowerShell in the project root after following the [build instructions](development.md) and [preparing the model](model-format.md). The launcher selects the Release executable and local INT8 model. Use Windows Terminal with a Unicode font. A window at least 85 columns wide and 24 rows tall gives the full-size wordmark, keyboard and timeline.

## First take

~~~powershell
.\orpheus.cmd
~~~

The title animates while Orpheus warms up the GPU. At **READY**, the microphone is off. Press **Space** and wait for **REC** before playing. Check that the input meter moves with the piano. If it regularly shows **CLIP**, lower the microphone gain. Press **Space** again to stop and review the transcript.

| Key | Action |
| --- | --- |
| Space, Enter or R | Start, stop, or start a new take from review |
| ← / → or mouse wheel | Move one column earlier or later. ↑ / ↓ and K / J also work |
| Page Up / Page Down | Move one screen earlier or later |
| Home / End | Go to the start or return to the latest events |
| C | Switch between chord names and individual strikes |
| S | Run offline refinement and save MIDI |
| W | Save the captured 16 kHz audio as WAV |
| Q or Ctrl+C | Stop a recording for review, or quit from ready or review |

Review keeps the entire take available before and after saving. Scrolling during recording holds the visible columns in place while audio capture continues. Press **End** to follow new notes again. The range above the score shows which columns are visible. Mouse wheel support depends on the terminal.

Nothing is written automatically. Save either or both formats before starting again or quitting. The recorder picks a unique name such as `orpheus-20261225-153000.mid` in the current directory. The WAV uses the same stem. Repeating a save shows the existing filename. A new take clears the previous audio and transcript from the session. Saved files remain on disk. After MIDI refinement the next recording needs to warm up the live decoder again.

To select an input, run `.\orpheus.cmd live --list-devices`, then `.\orpheus.cmd live --device 0` or another listed index. The device list can change after plugging in a microphone. If the microphone cannot open, check Windows microphone access for desktop apps.

## Replay and single takes

Replay, a duration limit, named outputs or an event log select a single take that starts automatically. Press **Space**, **Enter**, **Q** or **Ctrl+C** to stop early. Named outputs are written after stopping. Use `--interactive` to try the recorder with replay or a duration limit. Manual saves are separate from named outputs and event mode.

| What you want | Command |
| --- | --- |
| Try the controls with recorded audio | `.\orpheus.cmd live --interactive --replay practice.wav` |
| Capture both outputs automatically | `.\orpheus.cmd live -o take.mid --save-wav take.wav` |
| Pick a microphone and export refined MIDI | `.\orpheus.cmd live --device 0 -o practice.mid` |
| Keep only the captured audio | `.\orpheus.cmd live --save-wav practice.wav` |
| Run for 30 seconds | `.\orpheus.cmd live --duration 30` |
| Watch a recording at its original pace | `.\orpheus.cmd live --replay practice.wav` |
| Compare a longer lookahead | `.\orpheus.cmd live --replay practice.wav --lookahead 150` |
| Save a text log of provisional events | `.\orpheus.cmd live --events > preview.txt` |

`--replay` supports the [offline input formats](m7.md) and never opens a microphone. It processes the recording without playing sound. `--duration` limits either source in whole seconds. Existing files require `--force`. Input and model paths are protected. See `.\orpheus.cmd live --help` for all options.

## Reading the preview

- The keyboard highlights sounding notes. **NOW** lists active pitches. **PEDAL** shows the current estimated sustain state. The meter measures peak input in dBFS.
- Read from left to right, with new notes entering on the right. Equal-width columns keep rapid strikes readable. **TIME** gives the actual onset. Higher pitches appear above lower ones. The bars show velocity, and **LENGTH** shows the sustained duration or **held**. Pedal changes have their own columns.
- Chord labels use overlapping strikes within 60 ms of the first attack, including across update boundaries. Standard triads, suspended chords and common extensions are recognized by pitch class. A slash indicates the bass of an inversion. Voicings can be ambiguous. Rolled chords, extra notes or missed pitches can change the label. Repeated strikes and unrecognized combinations stay separate.
- A chord column shows the velocity range and duration from first attack to last ending. Press **C** to inspect each strike's original onset, velocity and duration, including any pitches hidden in a crowded layout. Grouping only affects the dashboard. The event log and saved MIDI keep individual notes.
- The event log uses seconds on the recording clock. ON is a note attack, END is its sustained ending, and PEDAL is a predicted transition. Bracketed reasons identify inferred closures. Redirected stdout selects this log automatically. Status and summary messages use stderr.
- The engine aims to refresh every 50 ms. The default 100 ms lookahead gives the model some future audio. The inference number measures just the decoder request including audio preprocessing. Player-to-display delay also includes capture, the wait for an update, lookahead, scheduling and rendering. The [M8.2 measurements](../benchmarks/native/m82.md) used recorded inputs and a different startup history. Physical microphone latency is unmeasured.
- A merged update covers several adjacent intervals when the microphone consumer falls behind. A repetition or context stop can yield an incomplete preview. Later notes and pedal changes can be inaccurate, especially during dense playing. Preview events are provisional. This version refines the entire take after stopping when MIDI is requested.

## Audio and export

The microphone callback writes mono samples into a bounded queue. The consumer applies the same sinc resampler as file input, builds 16 kHz windows and runs CUDA. A queue overflow interrupts the take with an error to avoid silently shifting the recording clock. Device sample rates from 16 to 96 kHz are supported.

Orpheus fills missing history with silence at startup. It keeps ten seconds of rolling history, carries held notes and pedal across shifts, and flushes the final partial interval at stop. The preview uses compensated Tensor Core attention for the encoder and prompt cross-attention on supported GPUs, plus [requested-end stopping](../benchmarks/native/m82.md) every four choices. On the RTX 4050 Laptop GPU, [prompt self-attention](../benchmarks/native/m83.md) also uses compensated attention during preview and ordered tiling during offline MIDI refinement.

The interactive recorder retains one take in memory for optional saves (about 3.84 MB of samples per minute, plus event history). Single takes without output options use bounded history. Audio is written only with **W** or `--save-wav`. The WAV contains the 16 kHz mono float samples fed to the model and is subject to the 32-bit RIFF size limit. Closing the process loses the in-memory take.

**S** or `-o` starts a separate offline pass after the preview decoder is released. If the decoder keeps repeating in the final window, Orpheus can retry with five seconds of prior audio. If a gap remains, Orpheus retries with centered windows. An incomplete transcription prevents MIDI export. The recorder keeps the take available after an export failure. For important takes, save a WAV so you can retry transcription later. The MIDI contains sustained note durations. The terminal reports pedal predictions separately.

## Verification

The capture test uses miniaudio's silent backend. It exercises the callback and resampling without opening the system input. CPU tests cover queue wrap and overflow, history shifts, held state, partial tails, duplicate events and dashboard counters. To include a real GPU replay in CTest, point the build at a local recording of at least one second and the prepared INT8 model.

~~~powershell
cmake --preset release "-DORPHEUS_LIVE_FIXTURE:FILEPATH=$PWD/practice.wav" "-DORPHEUS_INT8_MODEL:FILEPATH=$PWD/build/piano-int8.safetensors"
cmake --build --preset release
ctest --preset release -R "^(capture|live|live_help|live_replay)$" --output-on-failure
~~~

The optional CLI test captures the first second into the ignored build tree, checks WAV length, compares refined MIDI byte for byte against the same offline schedule, and checks input and overwrite errors. It never uses a microphone.

For the optional Windows pseudoterminal test, use Python with `pywinpty` and `pyte` and a piano recording at least five seconds long. Run in the [development shell](development.md) with CUDA on PATH. The test replays three takes, checks manual stops and saves, and verifies that restarting leaves existing exports untouched.

~~~powershell
python tests/live_terminal.py build/native/release/orpheus.exe build/piano-int8.safetensors practice.wav
~~~
