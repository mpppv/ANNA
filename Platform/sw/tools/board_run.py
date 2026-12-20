#!/usr/bin/env python3
"""Non-interactive board run: program the FPGA, upload the firmware over JTAG,
run the TFLM menu entry and print everything the board says.

    python3 sw/tools/board_run.py [--selftest] [build/sw/main.bin] [build/out.bit]

--selftest runs the lab menu's NPU self-test instead of the inference.

Run from Platform/. The serial port is opened before the FPGA is programmed so
the bootloader's SYNC is not missed (no reset button needed).
"""
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time

sys.dont_write_bytecode = True

import serial

HERE = os.path.dirname(os.path.abspath(__file__))
PLATFORM = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(PLATFORM, "sw"))
import upload  # noqa: E402  (the platform's own uploader)

RUN_TIMEOUT_S = 900


def stop_hardware_manager():
    """Stop the JTAG side of Vivado only: hw_server, cs_server and the Vivado
    instances running program.tcl or the upload server. Synthesis runs, and
    anything that merely mentions those names, are left alone."""
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            name = open(f"/proc/{pid}/comm").read().strip()
            command = open(f"/proc/{pid}/cmdline").read()
        except OSError:
            continue
        jtag_vivado = name in ("vivado", "loader") and (
            "program.tcl" in command or "vivado_jtag_server.tcl" in command)
        if name in ("hw_server", "cs_server") or jtag_vivado:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass


def pump(ser, captured, until, timeout):
    """Echo serial output until `until` shows up in what was captured since `captured` started."""
    deadline = time.time() + timeout
    text = captured
    while until not in text:
        if time.time() > deadline:
            raise TimeoutError(f"timed out waiting for {until!r}")
        if ser.in_waiting:
            chunk = ser.read(ser.in_waiting).decode("utf-8", "replace")
            sys.stdout.write(chunk)
            sys.stdout.flush()
            text += chunk
        else:
            time.sleep(0.01)
    return text


def main():
    selftest = "--selftest" in sys.argv
    if selftest:
        sys.argv.remove("--selftest")
    bin_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PLATFORM, "build/sw/main.bin")
    bit_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(PLATFORM, "build/out.bit")
    bin_path, bit_path = os.path.abspath(bin_path), os.path.abspath(bit_path)
    if not selftest:
        # diff_test.sh builds firmware with synthetic inputs and all-zero golden
        # values: refuse anything that lacks the first public golden output.
        header = open(os.path.join(PLATFORM, "sw/models/public_testbench.h")).read()
        golden = header[header.index("public_golden_output"):]
        first = float(re.search(r"=\s*\{\s*\{\s*([-+\d.eE]+)", golden).group(1))
        with open(bin_path, "rb") as image:
            if struct.pack("<f", first) not in image.read():
                sys.exit(f">> [ERROR] {bin_path} does not contain the public test bench.")
    port = upload.find_port()
    if not port:
        sys.exit(">> [ERROR] No USB serial port found.")
    # Digilent boards expose JTAG on the first FTDI channel and the UART on the second.
    if port.endswith("USB0") and os.path.exists("/dev/ttyUSB1"):
        port = "/dev/ttyUSB1"

    with serial.Serial(port, 115200, timeout=0.1) as ser:
        ser.reset_input_buffer()
        print(f">> Listening on {port}; programming {bit_path} ...", flush=True)
        stop_hardware_manager()
        result = subprocess.run(
            ["vivado", "-mode", "batch", "-source", os.path.join(PLATFORM, "hw/program.tcl"),
             "-notrace", "-nolog", "-nojournal", "-tclargs", bit_path],
            cwd=os.path.join(PLATFORM, "build"), capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout[-3000:])
            print(result.stderr[-3000:])
            sys.exit(">> [ERROR] FPGA programming failed.")
        pump(ser, "", "SYNC", 30)
        print("\n>> Bootloader is up; uploading firmware ...", flush=True)

        upload.start_vivado_server()
        start = time.time()
        # Progress arrives many times a second; a minute of silence means the
        # JTAG link is dead (typically USB pass-through to WSL was reset).
        socket.setdefaulttimeout(60)
        if not upload.do_upload(bin_path):
            sys.exit(">> [ERROR] Upload failed.")
        print(f">> Upload took {time.time() - start:.0f} s", flush=True)

        ser.write(upload.BOOT_DONE)
        ser.flush()
        pump(ser, "", "main> ", 60)
        start = time.time()
        if selftest:
            # Lab menu -> NPU self-test. A command that hangs shows as a timeout
            # right after the line naming the case.
            ser.write(b"l")
            ser.flush()
            pump(ser, "", "lab0> ", 30)
            ser.write(b"n")
            ser.flush()
            pump(ser, "", "NPU self-test:", 120)
        else:
            ser.write(b"t")
            ser.flush()
            text = pump(ser, "", "Total for", RUN_TIMEOUT_S)
            pump(ser, text[text.index("Total for"):], "ms", 30)
        time.sleep(0.5)
        if ser.in_waiting:
            sys.stdout.write(ser.read(ser.in_waiting).decode("utf-8", "replace"))
        print(f"\n>> Board run finished ({time.time() - start:.0f} s wall clock for the 't' entry).")
    stop_hardware_manager()


if __name__ == "__main__":
    main()
