"""Security feature extraction for CADETS E3 data - based on actual data analysis."""

import re
import os
from typing import Dict, List, Any, Optional
import logging
from datetime import datetime
import pytz


class CADETSSecurityFeatureExtractor:
    """Security feature extraction based on actual CADETS E3 data analysis."""
    
    def __init__(self, config):
        """Initialize with actual CADETS E3 patterns."""
        self.config = config
        self.essential_features = config.essential_security_features
        
        # Based on actual CADETS data analysis
        self.common_programs = {
            'system_tools': ['lsof', 'find', 'vmstat', 'pkg', 'top', 'ps', 'netstat'],
            'shells': ['bash', 'sh', 'csh'],
            'network_services': ['sshd', 'imapd', 'master', 'pickup'],
            'interpreters': ['python2.7', 'python', 'perl'],
            'suspicious_rare': []  # Programs that appear rarely but might be suspicious
        }
        
        # Actual file paths found in CADETS
        self.system_paths = {
            '/bin/', '/usr/bin/', '/usr/sbin/', '/sbin/',
            '/etc/', '/var/', '/usr/home/', '/root/',
            '/lib/', '/usr/lib/', '/usr/local/',
            '/var/log/', '/var/run/', '/var/spool/'
        }
        
        # Sensitive files from actual data (general patterns only)
        self.sensitive_files = {
            '/etc/libmap.conf', '/etc/passwd', '/etc/shadow',
            '/var/run/ld-elf.so.hints', '.cshrc', '.profile', 
            '.login', '.rhosts', '/usr/home/darpa/'
        }
        
        # General suspicious patterns (not attack-specific)
        self.suspicious_patterns = {
            'temp_executables': ['/tmp/', '/var/tmp/'],  # Executables in temp dirs
            'hidden_files': ['/.', '/.ssh/', '/.gnupg/'],  # Hidden config access
            'library_paths': ['/lib/', '/usr/lib/'],  # Unusual library operations
            'log_tampering': ['/var/log/'],  # Log file modifications
        }
        
        # Actual event types from data (high frequency = normal, low = suspicious)
        self.event_frequency = {
            'very_common': ['EVENT_READ', 'EVENT_CLOSE', 'EVENT_FCNTL', 'EVENT_MMAP', 'EVENT_OPEN'],
            'common': ['EVENT_LSEEK', 'EVENT_MODIFY_PROCESS', 'EVENT_CREATE_OBJECT'],
            'moderate': ['EVENT_WRITE', 'EVENT_FORK', 'EVENT_EXIT', 'EVENT_EXECUTE'],
            'suspicious': ['EVENT_CONNECT', 'EVENT_SENDTO', 'EVENT_RECVFROM', 'EVENT_SIGNAL'],
            'rare': ['EVENT_MPROTECT', 'EVENT_FLOWS_TO', 'EVENT_OTHER']
        }
        
        # Network indicators (from NetFlow data)
        self.network_patterns = {
            'internal_ips': ['10.0.', '192.168.', '127.0.', '172.'],
            'suspicious_ports': [4444, 5555, 6666, 7777, 8888, 9999, 1234, 31337],
            'common_ports': [22, 80, 443, 53, 25, 110, 143]
        }
        
        # Specific CADETS attack indicators (based on the dataset)
        self.cadets_attack_indicators = {
            'kernel_access': ['kernel_mem.txt', '/dev/kmem', '/dev/mem'],
            'darpa_specific': ['/usr/home/darpa/', 'darpa'],
            'privilege_commands': ['sudo', 'su', 'setuid', 'chmod 777', 'chown root'],
            'persistence_locations': ['.cshrc', '.profile', '.login', '/etc/crontab']
        }
        
        logging.info("CADETSSecurityFeatureExtractor initialized with actual CADETS patterns")
    
    def extract_features(self, event_data: Dict) -> Dict[str, float]:
        """Extract security features from actual CADETS event data.
        
        Args:
            event_data: Parsed CADETS event with properties.map fields
            
        Returns:
            Dictionary of security feature scores (0.0 to 1.0)
        """
        features = {}
        
        # Extract actual CADETS event properties
        properties = event_data.get('properties', {}).get('map', {})
        exec_prog = properties.get('exec', '')
        ppid = properties.get('ppid', '')
        fd = properties.get('fd', '')
        return_value = properties.get('return_value', '')
        
        event_type = event_data.get('type', '')
        timestamp = event_data.get('timestampNanos', 0)
        predicate_path = event_data.get('predicateObjectPath', {}).get('string', '')
        
        # Process each security feature based on actual data
        for feature_name in self.essential_features:
            if hasattr(self, f'_check_{feature_name}'):
                feature_func = getattr(self, f'_check_{feature_name}')
                features[feature_name] = feature_func(
                    exec_prog, predicate_path, event_type, properties, timestamp
                )
            else:
                features[feature_name] = 0.0
        
        return features
    
    def _check_privilege_escalation(self, exec_prog: str, file_path: str, event_type: str, 
                                   properties: Dict, timestamp: int) -> float:
        """Check for privilege escalation based on actual CADETS patterns."""
        score = 0.0
        
        # Check for privilege-related commands
        for cmd in self.cadets_attack_indicators['privilege_commands']:
            if cmd in exec_prog.lower() or cmd in file_path.lower():
                score += 0.6
        
        # Root process (ppid=1) doing unusual things
        if properties.get('ppid') == '1' and event_type in ['EVENT_EXECUTE', 'EVENT_WRITE']:
            if exec_prog not in self.common_programs['system_tools']:
                score += 0.4
        
        # Access to sensitive files
        for sensitive in self.sensitive_files:
            if sensitive in file_path:
                if event_type == 'EVENT_WRITE':
                    score += 0.8
                elif event_type == 'EVENT_READ':
                    score += 0.4
        
        return min(score, 1.0)
    
    def _check_system_file_access(self, exec_prog: str, file_path: str, event_type: str,
                                 properties: Dict, timestamp: int) -> float:
        """Check for system file access based on actual paths."""
        score = 0.0
        
        if file_path and file_path != '<unknown>':
            # Check against actual system paths found in data
            for sys_path in self.system_paths:
                if file_path.startswith(sys_path):
                    if event_type == 'EVENT_WRITE':
                        score += 0.9
                    elif event_type == 'EVENT_EXECUTE':
                        score += 0.7
                    elif event_type == 'EVENT_READ':
                        # Reading system files is more common, less suspicious
                        score += 0.3
                    break
        
        return min(score, 1.0)
    
    def _check_external_connection(self, exec_prog: str, file_path: str, event_type: str,
                                  properties: Dict, timestamp: int) -> float:
        """Check for external network connections."""
        score = 0.0
        
        if event_type in ['EVENT_SENDTO', 'EVENT_RECVFROM', 'EVENT_CONNECT']:
            # Network activity is inherently suspicious in this context
            score += 0.6
            
            # Check if the address is external (from properties)
            address = properties.get('address', '')
            if address and not any(addr in address for addr in self.network_patterns['internal_ips']):
                score += 0.8
        
        return min(score, 1.0)
    
    def _check_data_exfiltration(self, exec_prog: str, file_path: str, event_type: str,
                                properties: Dict, timestamp: int) -> float:
        """Check for data exfiltration patterns."""
        score = 0.0
        
        # Large reads followed by network activity (pattern detection)
        if event_type == 'EVENT_READ' and file_path.startswith('/usr/home/'):
            score += 0.4
        
        # Network data transfer
        if event_type == 'EVENT_SENDTO':
            score += 0.6
        
        # Suspicious file access by network programs
        if exec_prog in self.common_programs['network_services']:
            if file_path and any(sens in file_path for sens in self.sensitive_files):
                score += 0.7
        
        return min(score, 1.0)
    
    def _check_kernel_access(self, exec_prog: str, file_path: str, event_type: str,
                            properties: Dict, timestamp: int) -> float:
        """Check for kernel memory access (specific to CADETS)."""
        score = 0.0
        
        # Check for kernel access patterns found in actual data
        for kernel_indicator in self.cadets_attack_indicators['kernel_access']:
            if kernel_indicator in file_path:
                score += 0.9  # Very suspicious
        
        # Memory mapping with execute permissions
        if event_type == 'EVENT_MMAP' and 'PROT_EXEC' in str(properties):
            score += 0.6
        
        return min(score, 1.0)
    
    def _check_unusual_time_activity(self, exec_prog: str, file_path: str, event_type: str,
                                    properties: Dict, timestamp: int) -> float:
        """Check for activity during unusual hours."""
        score = 0.0
        
        try:
            # Convert nanoseconds to datetime
            dt = datetime.fromtimestamp(timestamp / 1000000000, tz=pytz.timezone('US/Eastern'))
            hour = dt.hour
            
            # CADETS data is from enterprise environment - unusual hours are suspicious
            if hour >= 22 or hour <= 6:  # 10 PM to 6 AM
                score += 0.5
                
                # Extra suspicious if doing file operations during off hours
                if event_type in ['EVENT_WRITE', 'EVENT_EXECUTE', 'EVENT_CREATE_OBJECT']:
                    score += 0.3
            
            # Weekend activity
            if dt.weekday() >= 5:  # Saturday=5, Sunday=6
                score += 0.2
                
        except:
            pass
        
        return min(score, 1.0)
    
    def _check_rapid_file_access(self, exec_prog: str, file_path: str, event_type: str,
                                properties: Dict, timestamp: int) -> float:
        """Check for rapid file access patterns."""
        score = 0.0
        
        # High frequency programs doing file operations
        if exec_prog == 'lsof' and event_type in ['EVENT_READ', 'EVENT_OPEN']:
            # lsof is very common in CADETS, but rapid access to sensitive areas is suspicious
            if any(sens in file_path for sens in self.sensitive_files):
                score += 0.6
        
        # Rapid file system enumeration
        if exec_prog == 'find' and event_type == 'EVENT_READ':
            if '/usr/home/' in file_path or '/etc/' in file_path:
                score += 0.4
        
        return min(score, 1.0)
    
    def _check_process_injection(self, exec_prog: str, file_path: str, event_type: str,
                                properties: Dict, timestamp: int) -> float:
        """Check for process injection techniques."""
        score = 0.0
        
        # Memory mapping to executable regions
        if event_type == 'EVENT_MMAP':
            score += 0.3
        
        # Process modification events
        if event_type == 'EVENT_MODIFY_PROCESS':
            score += 0.5
        
        # Signal injection
        if event_type == 'EVENT_SIGNAL':
            score += 0.7
        
        return min(score, 1.0)
    
    def _check_defense_evasion(self, exec_prog: str, file_path: str, event_type: str,
                              properties: Dict, timestamp: int) -> float:
        """Check for defense evasion techniques."""
        score = 0.0
        
        # Log file access
        if '/var/log/' in file_path and event_type == 'EVENT_WRITE':
            score += 0.8
        
        # Modifying system configuration
        if file_path in ['/etc/libmap.conf', '/var/run/ld-elf.so.hints']:
            if event_type == 'EVENT_WRITE':
                score += 0.7
        
        # Process hiding or manipulation
        if exec_prog in ['ps', 'top', 'netstat'] and event_type == 'EVENT_MODIFY_PROCESS':
            score += 0.6
        
        return min(score, 1.0)
    
    def _check_persistence_creation(self, exec_prog: str, file_path: str, event_type: str,
                                   properties: Dict, timestamp: int) -> float:
        """Check for persistence mechanism creation."""
        score = 0.0
        
        # Writing to persistence locations found in actual data
        for persist_location in self.cadets_attack_indicators['persistence_locations']:
            if persist_location in file_path and event_type == 'EVENT_WRITE':
                score += 0.8
        
        # Creating new files in home directories
        if file_path.startswith('/usr/home/') and event_type == 'EVENT_CREATE_OBJECT':
            score += 0.4
        
        return min(score, 1.0)
    
    def _check_suspicious_program_execution(self, exec_prog: str, file_path: str, event_type: str,
                                           properties: Dict, timestamp: int) -> float:
        """Check for execution of suspicious programs."""
        score = 0.0
        
        # Programs not commonly seen in CADETS data
        common_all = (self.common_programs['system_tools'] + 
                     self.common_programs['shells'] + 
                     self.common_programs['network_services'] +
                     self.common_programs['interpreters'])
        
        if event_type == 'EVENT_EXECUTE' and exec_prog not in common_all:
            score += 0.5
        
        # Execution from unusual locations
        if event_type == 'EVENT_EXECUTE' and file_path:
            if not any(file_path.startswith(sp) for sp in ['/bin/', '/usr/bin/', '/usr/sbin/']):
                score += 0.6
        
        return min(score, 1.0)
    
    def _check_file_permission_changes(self, exec_prog: str, file_path: str, event_type: str,
                                      properties: Dict, timestamp: int) -> float:
        """Check for file permission changes."""
        score = 0.0
        
        # FILE_ATTRIBUTES modification events
        if event_type == 'EVENT_MODIFY_FILE_ATTRIBUTES':
            score += 0.6
            
            # Particularly suspicious on system files
            if any(file_path.startswith(sp) for sp in ['/etc/', '/bin/', '/usr/bin/']):
                score += 0.8
        
        return min(score, 1.0)
    
    def _check_network_service_abuse(self, exec_prog: str, file_path: str, event_type: str,
                                    properties: Dict, timestamp: int) -> float:
        """Check for network service abuse."""
        score = 0.0
        
        # Network services accessing unusual files
        if exec_prog in self.common_programs['network_services']:
            if event_type in ['EVENT_READ', 'EVENT_WRITE']:
                # SSH service accessing non-standard files
                if exec_prog == 'sshd' and not any(std in file_path for std in ['/etc/ssh/', '/var/log/', '/dev/']):
                    score += 0.7
                
                # Mail services accessing system files
                if exec_prog in ['imapd', 'master', 'pickup']:
                    if any(file_path.startswith(sp) for sp in ['/etc/', '/bin/']):
                        score += 0.6
        
        return min(score, 1.0)
    
    def _check_python_script_anomaly(self, exec_prog: str, file_path: str, event_type: str,
                                     properties: Dict, timestamp: int) -> float:
        """Check for Python script anomalies (python2.7 is very common in CADETS)."""
        score = 0.0
        
        if exec_prog == 'python2.7':
            # Python accessing system files
            if event_type == 'EVENT_READ' and any(file_path.startswith(sp) for sp in ['/etc/', '/var/log/']):
                score += 0.4
            
            # Python creating files in system directories
            if event_type == 'EVENT_CREATE_OBJECT' and any(file_path.startswith(sp) for sp in ['/bin/', '/etc/']):
                score += 0.8
            
            # Network activity from Python
            if event_type in ['EVENT_SENDTO', 'EVENT_RECVFROM']:
                score += 0.5
        
        return min(score, 1.0)
    
    def _check_event_sequence_anomaly(self, exec_prog: str, file_path: str, event_type: str,
                                     properties: Dict, timestamp: int) -> float:
        """Check for unusual event type sequences."""
        score = 0.0
        
        # Rare events are more suspicious
        if event_type in self.event_frequency['rare']:
            score += 0.8
        elif event_type in self.event_frequency['suspicious']:
            score += 0.5
        elif event_type in self.event_frequency['moderate']:
            score += 0.2
        
        # Memory protection changes
        if event_type == 'EVENT_MPROTECT':
            score += 0.9
        
        return min(score, 1.0)