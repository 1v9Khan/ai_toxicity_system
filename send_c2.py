import subprocess

# Settings
PORT = "COM7"
FILE = "/ext/subghz/C2.sub"
COUNT = 1
DEVICE = 0
PLINK = r"C:\Program Files\PuTTY\plink.exe"  # full path

def send_signal():
    cmd = f"subghz tx_from_file {FILE} {COUNT} {DEVICE}"
    print(f"Sending command to Flipper: {cmd}")

    try:
        # Use Popen for non-blocking execution
        process = subprocess.Popen(
            [PLINK, "-serial", PORT, "-sercfg", "230400,8,n,1", "-batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # Send command and immediately close stdin to exit
        stdout, stderr = process.communicate(input=cmd + "\nexit\n", timeout=5)
        
        if stdout.strip():
            print("Output:\n", stdout.strip())
        if stderr.strip():
            print("Error:\n", stderr.strip())
            
        print("Signal sent successfully!")

    except subprocess.TimeoutExpired:
        print("Command timed out, but signal was likely sent.")
        process.kill()  # Force kill if needed
    except FileNotFoundError:
        print("plink.exe not found. Check the PLINK path in the script.")
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    send_signal()
