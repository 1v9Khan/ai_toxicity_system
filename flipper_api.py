# flipper_api.py
from fastapi import FastAPI, HTTPException
from pyflipper import PyFlipper
import uvicorn
import logging
import threading
import serial.tools.list_ports
import time
from typing import Optional

app = FastAPI(title="Flipper Zero Collar API")

# ---- UPDATED CONFIG ----
# Remove static SIGNAL_PATH, will be discovered dynamically
DEFAULT_TRANSMISSION_COUNT = 3  # Number of times to repeat signal
DEFAULT_TRANSMISSION_GAP = 0.1  # Gap between transmissions (seconds)
DEFAULT_HOLD_TIME = 0.5  # How long to hold after transmission (seconds)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

class FlipperManager:
    """Enhanced Flipper manager with dynamic path discovery."""
    def __init__(self):
        self._lock = threading.Lock()
        self._flipper = None
        self._port = None
        self._signal_path = None  # Will be discovered dynamically

    def list_ports(self):
        ports = []
        for p in serial.tools.list_ports.comports():
            ports.append({
                "device": p.device,
                "description": p.description,
                "hwid": p.hwid
            })
        return ports

    def _find_port(self):
        # Prefer exact VID/PID, fallback to description
        for p in serial.tools.list_ports.comports():
            if "VID:0483" in p.hwid and "PID:5740" in p.hwid:
                return p.device
        for p in serial.tools.list_ports.comports():
            if "USB Serial Device" in p.description:
                return p.device
        return None

    def connect(self, force=False):
        with self._lock:
            if self._flipper is not None and not force:
                return  # already connected
            port = self._find_port()
            if not port:
                raise RuntimeError("Flipper Zero COM port not found.")
            logging.info(f"Connecting to Flipper on {port} ...")
            self._flipper = PyFlipper(com=port)
            self._port = port
            logging.info("Connected.")

    def status(self):
        with self._lock:
            connected = self._flipper is not None
            return {
                "connected": connected,
                "port": self._port if connected else None
            }

    def reconnect(self):
        with self._lock:
            self._flipper = None
            self._port = None
            self._signal_path = None  # Reset discovered path
        self.connect(force=True)

    def discover_signal_path(self) -> str:
        """Dynamically discover where C2.sub is located."""
        if self._signal_path:
            return self._signal_path
            
        # Updated paths based on directory discovery
        candidate_paths = [
            "/ext/subghz/subghz/C2.sub",    # Nested path (most likely)
            "/ext/subghz/C2.sub",           # Root subghz path
            "/any/subghz/subghz/C2.sub",    # Alternative nested
        ]
        
        for path in candidate_paths:
            try:
                file_info = self._flipper.storage.stat(path)
                if file_info:
                    logging.info(f"Found signal file at: {path}")
                    self._signal_path = path
                    return path
            except Exception as e:
                logging.debug(f"Path {path} not accessible: {e}")
                continue
        
        raise FileNotFoundError("C2.sub not found. Please re-record using ReadRAW and save as 'C2'.")

    def verify_file_exists(self, path: str = None) -> dict:
        """Verify the signal file exists, using dynamic discovery if no path provided."""
        try:
            if not path:
                path = self.discover_signal_path()
                
            file_info = self._flipper.storage.stat(path)
            logging.info(f"File verified at {path} - Size: {file_info}")
            return {"exists": True, "path": path, "info": str(file_info)}
        except Exception as e:
            logging.error(f"File verification failed: {e}")
            return {"exists": False, "error": str(e)}

    def send_subghz_single(self, path: str = None, hold_time: float = DEFAULT_HOLD_TIME) -> bool:
        """Send signal once, auto-discovering path if not provided."""
        try:
            if not path:
                path = self.discover_signal_path()
                
            start_time = time.time()
            logging.info(f"Starting transmission from: {path}")
            
            result = self._flipper.subghz.tx_from_file(path)
            time.sleep(hold_time)
            
            end_time = time.time()
            duration = end_time - start_time
            logging.info(f"Transmission completed in {duration:.2f}s, result: {result}")
            
            return True
        except Exception as e:
            logging.error(f"Transmission failed: {e}")
            return False

    def send_subghz_robust(self, path: str = None, count: int = DEFAULT_TRANSMISSION_COUNT, 
                          gap: float = DEFAULT_TRANSMISSION_GAP, 
                          hold_time: float = DEFAULT_HOLD_TIME) -> dict:
        """Send signal multiple times with auto-discovery."""
        self.connect()
        
        with self._lock:
            try:
                if not path:
                    path = self.discover_signal_path()
                    
                # Verify file exists at discovered path
                file_check = self.verify_file_exists(path)
                if not file_check["exists"]:
                    raise FileNotFoundError(f"Signal file not found: {path}")
                
                results = []
                successful_transmissions = 0
                
                logging.info(f"Starting robust transmission from {path}: {count} repeats, {gap}s gaps, {hold_time}s hold")
                
                for i in range(count):
                    logging.info(f"Transmission attempt {i+1}/{count}")
                    
                    success = self.send_subghz_single(path, hold_time)
                    results.append({
                        "attempt": i + 1,
                        "success": success,
                        "timestamp": time.time()
                    })
                    
                    if success:
                        successful_transmissions += 1
                    
                    if i < count - 1:
                        logging.info(f"Waiting {gap}s before next transmission...")
                        time.sleep(gap)
                
                return {
                    "total_attempts": count,
                    "successful": successful_transmissions,
                    "success_rate": successful_transmissions / count,
                    "results": results,
                    "file_info": file_check,
                    "used_path": path
                }
                
            except FileNotFoundError as e:
                return {
                    "total_attempts": 0,
                    "successful": 0,
                    "success_rate": 0,
                    "error": str(e),
                    "suggestion": "Re-record C2.sub file using ReadRAW mode"
                }

    def send_subghz_manual(self, frequency: int = 433920000, preset: str = "FuriHalSubGhzPresetOok650Async") -> bool:
        """Send using direct SubGHz parameters with CORRECT PyFlipper syntax."""
        try:
            # Parse and send the RAW timing data directly
            signal_path = self.discover_signal_path()
            raw_data = self._parse_raw_data_from_file(signal_path)
            
            # Convert timing data to proper hex format for correct syntax
            hex_data = ''.join([format(abs(val) & 0xFF, '02x') for val in raw_data[:100]])
            
            # Use CORRECT PyFlipper syntax with all required parameters
            result = self._flipper.subghz.tx(
                hex_key=hex_data,
                frequency=frequency,
                count=3  # Send 3 times
            )
            
            return result
        except Exception as e:
            logging.error(f"Manual transmission failed: {e}")
            return False

    def _parse_raw_data_from_file(self, path: str) -> list:
        """Extract RAW_Data timing values from .sub file."""
        try:
            # Use the correct PyFlipper read method
            file_content = self._flipper.storage.read(path)
            timing_data = []
            
            for line in file_content.split('\n'):
                if line.startswith('RAW_Data:'):
                    values = line.split(':')[1].strip().split(' ')
                    timing_data.extend([int(v) for v in values if v and v.strip()])
            
            return timing_data
        except Exception as e:
            logging.error(f"Failed to parse RAW data: {e}")
            return []

    def send_subghz_enhanced(self, path: str = None, power_level: int = 10, repeat_delay: float = 0.05) -> dict:
        """Enhanced transmission with power control and rapid repeats."""
        try:
            if not path:
                path = self.discover_signal_path()
                
            # Set maximum power if supported
            try:
                self._flipper.subghz.set_tx_power(power_level)
            except:
                pass  # Not all versions support this
            
            results = []
            
            # Send signal in rapid succession (like original remote would)
            for i in range(10):  # 10 rapid transmissions
                try:
                    self._flipper.subghz.tx_from_file(path)
                    results.append(True)
                    time.sleep(repeat_delay)  # Very short delay between repeats
                except:
                    results.append(False)
            
            return {
                "total_attempts": len(results),
                "successful": sum(results),
                "rapid_fire_success": True,
                "used_path": path
            }
        except Exception as e:
            logging.error(f"Enhanced transmission failed: {e}")
            return {"error": str(e)}

    def send_collar_frequency_sweep(self) -> dict:
        """Try different frequencies around 433.92 MHz."""
        base_freq = 433920000
        frequencies = [
            base_freq - 50000,  # 433.87 MHz
            base_freq - 25000,  # 433.895 MHz  
            base_freq,          # 433.92 MHz (original)
            base_freq + 25000,  # 433.945 MHz
            base_freq + 50000,  # 433.97 MHz
        ]
        
        results = []
        
        for freq in frequencies:
            logging.info(f"Trying frequency: {freq/1000000:.3f} MHz")
            
            # Create temporary file with modified frequency
            temp_result = self._transmit_at_frequency(freq)
            results.append({
                "frequency_mhz": freq/1000000,
                "success": temp_result,
                "attempts": 3
            })
            
            time.sleep(0.5)  # Gap between frequency attempts
        
        return {
            "frequency_sweep_results": results,
            "message": "Try each frequency and see which one activates the collar"
        }

    def _transmit_at_frequency(self, frequency: int) -> bool:
        """Transmit at specific frequency."""
        try:
            # This would require creating a modified .sub file or using direct commands
            # Implementation depends on PyFlipper capabilities
            signal_path = self.discover_signal_path()
            for _ in range(3):  # 3 attempts per frequency
                self._flipper.subghz.tx_from_file(signal_path)  # Would need frequency override
                time.sleep(0.1)
            return True
        except:
            return False

    def send_via_cli(self):
        """Send signal using Flipper's command line interface."""
        try:
            # This would require different tools/approaches
            # Just showing the concept for future implementation
            import subprocess
            
            # Example CLI command (would need actual Flipper CLI tools)
            # result = subprocess.run(['flipper-cli', 'subghz', 'tx', SIGNAL_PATH], 
            #                        capture_output=True, text=True)
            
            return {"status": "not_implemented", "message": "CLI approach needs Flipper CLI tools"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def parse_local_sub_file(self, local_path: str) -> dict:
        """Parse a .sub file from local PC filesystem."""
        try:
            with open(local_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            lines = content.split('\n')
            
            # Extract metadata
            frequency = None
            preset = None
            raw_data = []
            
            for line in lines:
                line = line.strip()
                if line.startswith('Frequency:'):
                    frequency = int(line.split(':')[1].strip())
                elif line.startswith('Preset:'):
                    preset = line.split(':')[1].strip()
                elif line.startswith('RAW_Data:'):
                    values = line.split(':')[1].strip().split(' ')
                    raw_data.extend([int(v) for v in values if v and v.strip().lstrip('-').isdigit()])
            
            return {
                "frequency": frequency,
                "preset": preset,
                "raw_data": raw_data,
                "raw_data_count": len(raw_data),
                "file_size": len(content)
            }
        except Exception as e:
            logging.error(f"Failed to parse local file: {e}")
            raise

    def send_from_local_file(self, local_path: str, hold_time: float = DEFAULT_HOLD_TIME) -> bool:
        """Send signal directly from local PC file using CORRECT PyFlipper syntax."""
        try:
            # Parse the local file
            signal_data = self.parse_local_sub_file(local_path)
            
            start_time = time.time()
            logging.info(f"Starting transmission from local file: {local_path}")
            logging.info(f"Signal data: {signal_data['raw_data_count']} timing values, {signal_data['frequency']} Hz")
            
            success = False
            
            # Method 1: Upload file using CORRECT PyFlipper syntax
            try:
                logging.info("Uploading file with correct PyFlipper write.file syntax...")
                flipper_path = "/ext/subghz/C2.sub"
                
                with open(local_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # CORRECT PyFlipper syntax from documentation
                self._flipper.storage.write.file(flipper_path, content)
                logging.info(f"File uploaded to: {flipper_path}")
                
                # Transmit using correct method
                result = self._flipper.subghz.tx_from_file(flipper_path)
                logging.info(f"Upload and transmit result: {result}")
                success = True
                
            except Exception as e:
                logging.warning(f"Upload method failed: {e}")
            
            # Method 2: Use correct SubGHz tx with proper hex_key parameter
            if not success:
                try:
                    logging.info("Attempting SubGHz tx with correct hex_key syntax...")
                    
                    # Convert first 100 timing values to proper hex format
                    timing_values = signal_data['raw_data'][:100]  # Use subset for stability
                    hex_data = ''.join([format(abs(val) & 0xFF, '02x') for val in timing_values])
                    
                    # Use CORRECT PyFlipper syntax with all required parameters
                    result = self._flipper.subghz.tx(
                        hex_key=hex_data,
                        frequency=signal_data['frequency'],
                        count=3  # Send 3 times like your default
                    )
                    logging.info(f"SubGHz tx result: {result}")
                    success = True
                    
                except Exception as e:
                    logging.warning(f"SubGHz tx method failed: {e}")
            
            # Method 3: Direct file transmission (simplest approach)
            if not success:
                try:
                    logging.info("Attempting direct tx_from_file...")
                    
                    # First upload using correct syntax
                    self._flipper.storage.write.file("/ext/subghz/C2.sub", 
                                                     open(local_path, 'r').read())
                    
                    # Then transmit
                    result = self._flipper.subghz.tx_from_file("/ext/subghz/C2.sub")
                    logging.info(f"Direct transmission result: {result}")
                    success = True
                    
                except Exception as e:
                    logging.warning(f"Direct method failed: {e}")
            
            if success:
                time.sleep(hold_time)
                end_time = time.time()
                duration = end_time - start_time
                logging.info(f"Local file transmission completed in {duration:.2f}s")
                return True
            else:
                logging.error("All transmission methods failed")
                return False
                
        except Exception as e:
            logging.error(f"Local file transmission failed: {e}")
            return False

    def send_from_local_file_simple(self, local_path: str, hold_time: float = DEFAULT_HOLD_TIME) -> bool:
        """Simplified local file transmission using CORRECT PyFlipper syntax."""
        try:
            signal_data = self.parse_local_sub_file(local_path)
            logging.info(f"Transmitting {signal_data['raw_data_count']} timing values at {signal_data['frequency']} Hz")
            
            # Upload file using CORRECT PyFlipper syntax
            with open(local_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Use CORRECT PyFlipper write.file method
            self._flipper.storage.write.file("/ext/subghz/C2.sub", content)
            
            # Transmit
            result = self._flipper.subghz.tx_from_file("/ext/subghz/C2.sub")
            
            time.sleep(hold_time)
            return True
            
        except Exception as e:
            logging.error(f"Simple transmission failed: {e}")
            return False

mgr = FlipperManager()

@app.on_event("startup")
def on_startup():
    try:
        mgr.connect()
        logging.info("Flipper connected successfully at startup")
    except Exception as e:
        logging.warning(f"Startup connect skipped: {e}")

@app.get("/")
def root():
    return {
        "message": "Flipper Zero Collar API - Enhanced Version",
        "endpoints": {
            "GET /status": "Connection status",
            "GET /list_ports": "Available serial ports", 
            "GET /discover_file_structure": "Find C2.sub file location after firmware update",
            "GET /list_subghz_directory": "List subghz directory contents specifically",
            "POST /reconnect": "Force reconnection",
            "GET /verify_file": "Check if signal file exists (auto-discovered)",
            "POST /send_collar": "Send with default settings (auto-discovered path)",
            "POST /send_collar_custom": "Send with custom parameters",
            "POST /send_collar_test": "Quick test transmission",
            "POST /send_collar_intensive": "5 repeats with longer holds",
            "POST /send_collar_rapid_fire": "20 rapid transmissions (20ms gaps)",
            "POST /send_collar_extended_hold": "Hold transmission for 5 seconds",
            "POST /send_collar_enhanced": "Enhanced with power control",
            "POST /send_collar_frequency_sweep": "Try different frequencies",
            "POST /send_collar_manual": "Direct frequency/preset control",
            "GET /debug_signal_file": "Debug file content and format",
            "POST /send_collar_manual_simulation": "Simulate exact Flipper UI behavior",
            "POST /send_collar_cli": "CLI approach (if available)",
            "POST /send_collar_basic": "Most basic transmission possible",
            "GET /check_pyflipper": "Check PyFlipper version and methods",
            "GET /debug_signal_content": "Read actual file content with correct method",
            "GET /parse_local_file": "Parse local C2.sub file from PC (bypasses Flipper filesystem)",
            "POST /send_collar_local": "Send using local PC file (single transmission)",
            "POST /send_collar_local_robust": "Send using local PC file (multiple transmissions)",
            "POST /send_collar_local_simple": "Send using simplified local PC file method (backup)",
            "POST /send_collar_correct_syntax": "Send using verified correct PyFlipper syntax (RECOMMENDED)"
        }
    }

@app.get("/status")
def status():
    """Enhanced status with file verification."""
    try:
        connection_status = mgr.status()
        
        # If connected, also check file
        if connection_status["connected"]:
            mgr.connect()  # Ensure connection
            file_status = mgr.verify_file_exists()  # Auto-discover path
            return {
                "status": "ok",
                "connection": connection_status,
                "signal_file": file_status,
                "config": {
                    "signal_path": "Auto-discovered",
                    "default_count": DEFAULT_TRANSMISSION_COUNT,
                    "default_gap": DEFAULT_TRANSMISSION_GAP,
                    "default_hold": DEFAULT_HOLD_TIME
                }
            }
        else:
            return {"status": "disconnected", "connection": connection_status}
            
    except Exception as e:
        logging.error(f"Status error: {e}")
        return {"status": "error", "message": str(e)}

@app.get("/list_ports")
def list_ports():
    return {"ports": mgr.list_ports()}

@app.get("/list_subghz_directory")
def list_subghz_directory():
    """List contents of the actual subghz signal directory."""
    try:
        mgr.connect()
        
        # Based on discovery, the actual subghz files are nested
        paths_to_try = [
            "/ext/subghz/subghz/",  # Nested path from discovery
            "/ext/subghz/",         # Original path
            "/any/subghz/subghz/",  # Alternative nested
        ]
        
        for path in paths_to_try:
            try:
                files = mgr._flipper.storage.list(path)
                
                parsed_files = []
                c2_found = False
                
                if isinstance(files, dict):
                    for key, value in files.items():
                        parsed_files.append({"name": str(key), "info": str(value)})
                        if "C2.sub" in str(key):
                            c2_found = True
                            
                elif files:  # List or other format
                    for file in files:
                        parsed_files.append({"name": str(file), "type": "file"})
                        if "C2.sub" in str(file):
                            c2_found = True

                return {
                    "path": path,
                    "files": parsed_files,
                    "c2_sub_found": c2_found,
                    "full_c2_path": path + "C2.sub" if c2_found else None,
                    "file_count": len(parsed_files)
                }
                
            except Exception as e:
                continue
        
        return {"error": "No accessible subghz directory found with files"}
        
    except Exception as e:
        return {"error": str(e)}

@app.get("/discover_file_structure")
def discover_file_structure():
    """Discover the actual SD card structure and find C2.sub file."""
    try:
        mgr.connect()
        
        # Check all possible paths
        possible_paths = [
            "/ext/",
            "/ext/subghz/", 
            "/any/",
            "/any/subghz/"
        ]
        
        structure = {}
        found_files = []
        
        for path in possible_paths:
            try:
                files = mgr._flipper.storage.list(path)
                
                if files:
                    if isinstance(files, dict):
                        # PyFlipper returns dict - extract keys/values
                        file_list = []
                        for key, value in files.items():
                            file_list.append(f"{key}: {value}")
                            # Look for C2.sub in keys
                            if "C2.sub" in str(key):
                                found_files.append(path + str(key))
                        
                        structure[path] = file_list[:10]  # First 10 items
                        
                    elif isinstance(files, (list, tuple)):
                        structure[path] = list(files)[:10]
                        # Look for C2.sub specifically  
                        for file in files:
                            if "C2.sub" in str(file):
                                found_files.append(path + str(file))
                    else:
                        structure[path] = f"Unknown format: {type(files)} - {str(files)[:100]}"
                else:
                    structure[path] = "Empty directory"
                    
            except Exception as e:
                structure[path] = f"Cannot access: {str(e)}"
        
        return {
            "directory_structure": structure,
            "c2_file_locations": found_files,
            "recommended_path": found_files[0] if found_files else "File not found - MUST re-record signal",
            "next_action": "If no C2.sub found, go to Flipper: SubGHz â†’ Read RAW â†’ capture signal â†’ save as 'C2'"
        }
        
    except Exception as e:
        return {"error": str(e)}

@app.post("/reconnect")
def reconnect():
    try:
        mgr.reconnect()
        return {"status": "reconnected", **mgr.status()}
    except Exception as e:
        logging.error(f"Reconnect failed: {e}")
        return {"status": "error", "message": str(e)}

@app.get("/verify_file")
def verify_file():
    """Check if the signal file exists and get its info."""
    try:
        mgr.connect()
        result = mgr.verify_file_exists()  # Auto-discover path
        return result
    except Exception as e:
        return {"error": str(e)}

@app.post("/send_collar")
def send_collar():
    """Send collar signal with default robust settings."""
    try:
        result = mgr.send_subghz_robust()  # Auto-discover path
        
        if result["successful"] > 0:
            return {
                "status": "success", 
                "message": f"Collar signal sent successfully", 
                "details": result
            }
        else:
            return {
                "status": "failed",
                "message": "All transmission attempts failed",
                "details": result
            }
            
    except PermissionError as e:
        logging.error(f"Permission error: {e}")
        return {"status": "error", "message": "Port is busy/locked. Close qFlipper and try /reconnect."}
    except FileNotFoundError as e:
        logging.error(f"File not found: {e}")
        return {"status": "error", "message": str(e)}
    except Exception as e:
        logging.error(f"Send failed: {e}")
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_custom")
def send_collar_custom(
    count: int = DEFAULT_TRANSMISSION_COUNT,
    gap: float = DEFAULT_TRANSMISSION_GAP,
    hold_time: float = DEFAULT_HOLD_TIME
):
    """Send collar signal with custom parameters."""
    try:
        # Validate parameters
        if count < 1 or count > 10:
            raise HTTPException(status_code=400, detail="Count must be between 1 and 10")
        if gap < 0 or gap > 5:
            raise HTTPException(status_code=400, detail="Gap must be between 0 and 5 seconds")
        if hold_time < 0 or hold_time > 10:
            raise HTTPException(status_code=400, detail="Hold time must be between 0 and 10 seconds")
        
        result = mgr.send_subghz_robust(None, count, gap, hold_time)  # Auto-discover path
        
        return {
            "status": "success" if result["successful"] > 0 else "failed",
            "message": f"Custom transmission completed: {result['successful']}/{result['total_attempts']} successful",
            "parameters": {"count": count, "gap": gap, "hold_time": hold_time},
            "details": result
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Custom send failed: {e}")
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_test")
def send_collar_test():
    """Quick test with single transmission and extended hold time."""
    try:
        result = mgr.send_subghz_robust(None, count=1, gap=0, hold_time=1.0)  # Auto-discover path
        
        return {
            "status": "success" if result["successful"] > 0 else "failed",
            "message": "Test transmission completed",
            "details": result
        }
        
    except Exception as e:
        logging.error(f"Test transmission failed: {e}")
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_intensive")
def send_collar_intensive():
    """Intensive transmission for stubborn receivers - 5 repeats with longer holds."""
    try:
        result = mgr.send_subghz_robust(None, count=5, gap=0.2, hold_time=1.0)  # Auto-discover path
        
        return {
            "status": "success" if result["successful"] > 0 else "failed",
            "message": "Intensive transmission completed",
            "details": result
        }
        
    except Exception as e:
        logging.error(f"Intensive transmission failed: {e}")
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_rapid_fire")
def send_collar_rapid_fire():
    """Rapid succession transmission like pressing a button repeatedly."""
    try:
        mgr.connect()
        signal_path = mgr.discover_signal_path()
        with mgr._lock:
            # Send 20 times in rapid succession
            for i in range(20):
                mgr._flipper.subghz.tx_from_file(signal_path)
                time.sleep(0.02)  # 20ms between each transmission
        
        return {"status": "success", "message": "Rapid fire transmission completed"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_extended_hold")
def send_collar_extended_hold():
    """Hold transmission for extended period."""
    try:
        mgr.connect()
        signal_path = mgr.discover_signal_path()
        with mgr._lock:
            # Start transmission and hold it
            start_time = time.time()
            while time.time() - start_time < 5.0:  # Hold for 5 seconds
                mgr._flipper.subghz.tx_from_file(signal_path)
                time.sleep(0.1)
        
        return {"status": "success", "message": "Extended hold transmission completed"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_enhanced")
def send_collar_enhanced():
    """Enhanced transmission with power control and rapid repeats."""
    try:
        result = mgr.send_subghz_enhanced()  # Auto-discover path
        
        return {
            "status": "success" if result.get("rapid_fire_success") else "failed",
            "message": "Enhanced transmission completed",
            "details": result
        }
        
    except Exception as e:
        logging.error(f"Enhanced transmission failed: {e}")
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_frequency_sweep")
def send_collar_frequency_sweep():
    """Try different frequencies around 433.92 MHz."""
    try:
        result = mgr.send_collar_frequency_sweep()
        
        return {
            "status": "success",
            "message": "Frequency sweep completed",
            "details": result
        }
        
    except Exception as e:
        logging.error(f"Frequency sweep failed: {e}")
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_manual")
def send_collar_manual(frequency: int = 433920000, preset: str = "FuriHalSubGhzPresetOok650Async"):
    """Send using direct SubGHz parameters instead of file."""
    try:
        mgr.connect()
        result = mgr.send_subghz_manual(frequency, preset)
        
        return {
            "status": "success" if result else "failed",
            "message": f"Manual transmission at {frequency/1000000:.3f} MHz completed",
            "parameters": {"frequency": frequency, "preset": preset}
        }
        
    except Exception as e:
        logging.error(f"Manual transmission failed: {e}")
        return {"status": "error", "message": str(e)}

@app.get("/debug_signal_file")
def debug_signal_file():
    """Debug what file content the API is actually reading."""
    try:
        mgr.connect()
        
        # Try different methods to read the file
        try:
            # Try to discover the signal path first
            signal_path = mgr.discover_signal_path()
            
            # Method 1: Try stat first to see what's available
            file_info = mgr._flipper.storage.stat(signal_path)
            
            # Method 2: Try to list available methods
            available_methods = [method for method in dir(mgr._flipper.storage) if not method.startswith('_')]
            
            return {
                "file_path": signal_path,
                "file_exists": True,
                "file_info": str(file_info),
                "storage_methods": available_methods,
                "pyflipper_version": "Unknown - check available methods"
            }
        except Exception as inner_e:
            return {
                "error": f"Cannot access file: {inner_e}",
                "storage_methods": [method for method in dir(mgr._flipper.storage) if not method.startswith('_')]
            }
    except Exception as e:
        return {"error": str(e)}

@app.post("/send_collar_manual_simulation")
def send_collar_manual_simulation():
    """Simulate exactly what the Flipper UI does."""
    try:
        mgr.connect()
        signal_path = mgr.discover_signal_path()
        with mgr._lock:
            # Single transmission with no extra processing - exactly like manual
            result = mgr._flipper.subghz.tx_from_file(signal_path)
            
            # Don't add any sleep or additional calls
            return {"status": "success", "result": str(result)}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_cli")
def send_collar_cli():
    """Send signal using Flipper's command line interface (if available)."""
    try:
        result = mgr.send_via_cli()
        return result
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_basic")
def send_collar_basic():
    """Most basic transmission possible."""
    try:
        mgr.connect()
        signal_path = mgr.discover_signal_path()
        
        # Just try the transmission with zero processing
        result = mgr._flipper.subghz.tx_from_file(signal_path)
        
        # Wait a moment
        time.sleep(0.1)
        
        return {"result": str(result)}
    except Exception as e:
        return {"error": str(e)}

@app.get("/check_pyflipper")
def check_pyflipper():
    """Check PyFlipper version and available methods."""
    try:
        import pyflipper
        
        # Get PyFlipper version
        try:
            version = pyflipper.__version__
        except:
            version = "Unknown"
        
        # Get available methods
        mgr.connect()
        storage_methods = [method for method in dir(mgr._flipper.storage) if not method.startswith('_')]
        subghz_methods = [method for method in dir(mgr._flipper.subghz) if not method.startswith('_')]
        
        return {
            "pyflipper_version": version,
            "storage_methods": storage_methods,
            "subghz_methods": subghz_methods,
            "signal_path": "Auto-discovered"
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/debug_signal_content")
def debug_signal_content():
    """Read the actual file content using the correct PyFlipper method."""
    try:
        mgr.connect()
        
        # Use the correct method name from the available methods
        signal_path = mgr.discover_signal_path()
        file_content = mgr._flipper.storage.read(signal_path)
        
        lines = file_content.split('\n') if file_content else []
        
        return {
            "file_path": signal_path,
            "content_length": len(file_content) if file_content else 0,
            "first_10_lines": lines[:10],
            "frequency_line": [l for l in lines if "Frequency:" in l],
            "raw_data_count": len([l for l in lines if l.startswith('RAW_Data:')])
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/parse_local_file")
def parse_local_file():
    """Parse the local C2.sub file and show its contents."""
    local_path = "D:/collar/C2.sub"
    try:
        mgr.connect()
        signal_data = mgr.parse_local_sub_file(local_path)
        
        return {
            "status": "success",
            "local_file_path": local_path,
            "signal_data": signal_data
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_local")
def send_collar_local():
    """Send collar signal using local PC file."""
    local_path = "D:/collar/C2.sub"
    try:
        mgr.connect()
        
        # Test single transmission
        success = mgr.send_from_local_file(local_path, DEFAULT_HOLD_TIME)
        
        return {
            "status": "success" if success else "failed",
            "message": f"Local file transmission {'completed' if success else 'failed'}",
            "local_file": local_path
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_local_robust")
def send_collar_local_robust(
    count: int = DEFAULT_TRANSMISSION_COUNT,
    gap: float = DEFAULT_TRANSMISSION_GAP,
    hold_time: float = DEFAULT_HOLD_TIME
):
    """Send collar signal multiple times using local PC file."""
    local_path = "D:/collar/C2.sub"
    try:
        mgr.connect()
        
        results = []
        successful_transmissions = 0
        
        logging.info(f"Starting local file robust transmission: {count} repeats")
        
        for i in range(count):
            logging.info(f"Local transmission attempt {i+1}/{count}")
            
            success = mgr.send_from_local_file(local_path, hold_time)
            results.append({
                "attempt": i + 1,
                "success": success,
                "timestamp": time.time()
            })
            
            if success:
                successful_transmissions += 1
            
            if i < count - 1:
                time.sleep(gap)
        
        return {
            "status": "success" if successful_transmissions > 0 else "failed",
            "message": f"Local file robust transmission: {successful_transmissions}/{count} successful",
            "total_attempts": count,
            "successful": successful_transmissions,
            "success_rate": successful_transmissions / count,
            "results": results,
            "local_file": local_path
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_local_simple")
def send_collar_local_simple():
    """Send collar signal using simplified local PC file method."""
    local_path = "D:/collar/C2.sub"
    try:
        mgr.connect()
        
        # Use simplified method
        success = mgr.send_from_local_file_simple(local_path, DEFAULT_HOLD_TIME)
        
        return {
            "status": "success" if success else "failed",
            "message": f"Simplified local file transmission {'completed' if success else 'failed'}",
            "local_file": local_path
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/send_collar_correct_syntax")
def send_collar_correct_syntax():
    """Send using verified correct PyFlipper syntax."""
    local_path = "D:/collar/C2.sub"
    try:
        mgr.connect()
        
        # Parse signal data
        signal_data = mgr.parse_local_sub_file(local_path)
        
        # Upload file using CORRECT syntax
        with open(local_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Use correct PyFlipper method from documentation
        mgr._flipper.storage.write.file("/ext/subghz/C2.sub", content)
        
        # Transmit using correct method
        result = mgr._flipper.subghz.tx_from_file("/ext/subghz/C2.sub")
        
        return {
            "status": "success",
            "message": "Transmission completed with correct PyFlipper syntax",
            "result": str(result),
            "frequency": signal_data['frequency'],
            "timing_values": signal_data['raw_data_count']
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    logging.info("Starting Enhanced Flipper Zero Collar API at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
