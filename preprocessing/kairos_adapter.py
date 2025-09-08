"""Kairos-style preprocessing implementation for CrossGuard V2 - based on actual CADETS E3 data."""

import os
import re
import json
import psycopg2
from psycopg2 import extras as ex
import torch
from torch_geometric.data import TemporalData
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from typing import Dict, List, Any, Tuple, Optional
import logging
from tqdm import tqdm
import hashlib
import pytz
from datetime import datetime
import time
from time import mktime
import pickle


class KairosStylePreprocessor:
    """Kairos-style preprocessing implementation for CrossGuard V2 - based on actual CADETS E3 structure."""
    
    def __init__(self, data_config):
        """Initialize with data configuration."""
        self.config = data_config
        # Use updated database configuration
        self.db_config = {
            'database': data_config.db_name,
            'host': data_config.db_host,
            'user': data_config.db_user,
            'password': data_config.db_password,
            'port': data_config.db_port
        }
        self.raw_data_path = data_config.raw_data_path
        self.time_window_ns = 60000000000 * 15  # 15 minutes in nanoseconds (from Kairos config)
        
        # Actual CADETS E3 file list (from real data)
        self.filelist = [
            'ta1-cadets-e3-official.json',
            'ta1-cadets-e3-official.json.1', 
            'ta1-cadets-e3-official.json.2',
            'ta1-cadets-e3-official-1.json',
            'ta1-cadets-e3-official-1.json.1',
            'ta1-cadets-e3-official-1.json.2',
            'ta1-cadets-e3-official-1.json.3',
            'ta1-cadets-e3-official-1.json.4'
        ]
        
        # Edge types from actual Kairos config
        self.include_edge_type = [
            "EVENT_WRITE", "EVENT_READ", "EVENT_CLOSE", "EVENT_OPEN",
            "EVENT_EXECUTE", "EVENT_SENDTO", "EVENT_RECVFROM"
        ]
        
        # Relation mappings from actual Kairos config  
        self.rel2id = {
            'EVENT_WRITE': 1, 'EVENT_READ': 2, 'EVENT_CLOSE': 3,
            'EVENT_OPEN': 4, 'EVENT_EXECUTE': 5, 'EVENT_SENDTO': 6,
            'EVENT_RECVFROM': 7
        }
        self.id2rel = {v: k for k, v in self.rel2id.items()}
        
        # Reverse edge types from Kairos config
        self.edge_reversed = ["EVENT_ACCEPT", "EVENT_RECVFROM", "EVENT_RECVMSG"]
        
        # Database connection
        self.connect = None
        self.cur = None
        
        # Node features caching for optimization
        self._cached_node_features = None
        self._cached_nodeid2msg = None
        self._features_generated = False
        
        # Feature hasher (16-dimensional like Kairos)
        self.fh_string = FeatureHasher(n_features=16, input_type="string")
        
        logging.info("KairosStylePreprocessor initialized with actual CADETS E3 structure")
    
    def stringtomd5(self, originstr: str) -> str:
        """Hash function exactly from Kairos."""
        originstr = originstr.encode("utf-8")
        signaturemd5 = hashlib.sha256()
        signaturemd5.update(originstr)
        return signaturemd5.hexdigest()
    
    def ns_time_to_datetime_US(self, ns: int) -> str:
        """Convert nanosecond timestamp to US Eastern datetime string."""
        tz = pytz.timezone('America/New_York')
        dt = pytz.datetime.datetime.fromtimestamp(int(ns) // 1000000000, tz)
        s = dt.strftime('%Y-%m-%d %H:%M:%S')
        s += '.' + str(int(int(ns) % 1000000000)).zfill(9)
        return s
    
    def datetime_to_ns_time_US(self, date: str) -> int:
        """Convert US Eastern datetime string to nanosecond timestamp."""
        tz = pytz.timezone('America/New_York')
        timeArray = time.strptime(date, "%Y-%m-%d %H:%M:%S")
        dt = datetime.fromtimestamp(mktime(timeArray))
        timestamp = tz.localize(dt)
        timestamp = timestamp.timestamp()
        return int(timestamp * 1000000000)
    
    def init_database(self):
        """Initialize database connection."""
        try:
            self.connect = psycopg2.connect(
                database=self.db_config['database'],
                host=self.db_config['host'],
                user=self.db_config['user'],
                password=self.db_config['password'],
                port=self.db_config['port']
            )
            self.cur = self.connect.cursor()
            self._create_tables()
            logging.info("Database initialized successfully")
        except Exception as e:
            logging.error(f"Database initialization failed: {e}")
            raise
    
    def _create_tables(self):
        """Create database tables with exact Kairos schema."""
        tables = [
            """CREATE TABLE IF NOT EXISTS netflow_node_table (
                uuid VARCHAR(255), hash_id VARCHAR(255),
                src_addr VARCHAR(255), src_port VARCHAR(255),
                dst_addr VARCHAR(255), dst_port VARCHAR(255)
            )""",
            """CREATE TABLE IF NOT EXISTS subject_node_table (
                uuid VARCHAR(255), hash_id VARCHAR(255), exec_path TEXT
            )""",
            """CREATE TABLE IF NOT EXISTS file_node_table (
                uuid VARCHAR(255), hash_id VARCHAR(255), file_path TEXT
            )""",
            """CREATE TABLE IF NOT EXISTS node2id (
                hash_id VARCHAR(255), node_type VARCHAR(255),
                properties TEXT, index_id INTEGER
            )""",
            """CREATE TABLE IF NOT EXISTS event_table (
                src_hash VARCHAR(255), src_id INTEGER, relation_type VARCHAR(255),
                dst_hash VARCHAR(255), dst_id INTEGER, timestamp_rec BIGINT
            )"""
        ]
        
        for table_sql in tables:
            self.cur.execute(table_sql)
        self.connect.commit()
        logging.info("Database tables created")
    
    def process_netflow(self):
        """Process NetFlow objects from actual CADETS E3 logs."""
        logging.info("Processing NetFlow objects")
        netobjset = set()
        netobj2hash = {}
        
        for file in tqdm(self.filelist, desc="Processing NetFlow"):
            file_path = os.path.join(self.raw_data_path, file)
            if not os.path.exists(file_path):
                logging.warning(f"File not found: {file_path}")
                continue
                
            with open(file_path, "r") as f:
                for line in f:
                    if "NetFlowObject" in line:
                        try:
                            # Parse actual CADETS E3 NetFlow structure
                            data = json.loads(line)
                            netflow = data["datum"]["com.bbn.tc.schema.avro.cdm18.NetFlowObject"]
                            
                            nodeid = netflow["uuid"]
                            local_addr = netflow["localAddress"]
                            local_port = str(netflow["localPort"])
                            remote_addr = netflow["remoteAddress"]
                            remote_port = str(netflow["remotePort"])
                            
                            # Create node property string (Kairos style)
                            nodeproperty = f"{local_addr},{local_port},{remote_addr},{remote_port}"
                            hashstr = self.stringtomd5(nodeproperty)
                            netobj2hash[nodeid] = [hashstr, nodeproperty]
                            netobj2hash[hashstr] = nodeid
                            netobjset.add(hashstr)
                            
                        except Exception as e:
                            continue
        
        # Store in database exactly like Kairos
        datalist = []
        for key in netobj2hash.keys():
            if len(key) != 64:  # UUID vs hash distinction
                parts = netobj2hash[key][1].split(",")
                datalist.append([key, netobj2hash[key][0]] + parts)
        
        if datalist:
            sql = "INSERT INTO netflow_node_table VALUES %s"
            ex.execute_values(self.cur, sql, datalist, page_size=10000)
            self.connect.commit()
        
        logging.info(f"Processed {len(datalist)} NetFlow objects")
        return netobj2hash
    
    def process_subjects(self):
        """Process Subject objects from actual CADETS E3 logs."""
        logging.info("Processing Subject objects")
        subject_obj2hash = {}
        
        for file in tqdm(self.filelist, desc="Processing Subjects"):
            file_path = os.path.join(self.raw_data_path, file)
            if not os.path.exists(file_path):
                continue
                
            with open(file_path, "r") as f:
                for line in f:
                    if "Event" in line:
                        try:
                            # Parse actual CADETS E3 Event structure to get exec info
                            data = json.loads(line)
                            event = data["datum"]["com.bbn.tc.schema.avro.cdm18.Event"]
                            
                            # Get subject UUID
                            subject_uuid = event["subject"]["com.bbn.tc.schema.avro.cdm18.UUID"]
                            
                            # Get exec from properties (actual CADETS structure)
                            properties = event.get("properties", {}).get("map", {})
                            exec_path = properties.get("exec", "unknown")
                            
                            if exec_path != "unknown":
                                subject_obj2hash[subject_uuid] = exec_path
                                
                        except Exception as e:
                            continue
        
        # Store in database exactly like Kairos
        datalist = []
        for uuid, exec_path in subject_obj2hash.items():
            if len(uuid) != 64:  # UUID vs hash distinction
                hash_id = self.stringtomd5(exec_path)
                datalist.append([uuid, hash_id, exec_path])
        
        if datalist:
            sql = "INSERT INTO subject_node_table VALUES %s"
            ex.execute_values(self.cur, sql, datalist, page_size=10000)
            self.connect.commit()
        
        logging.info(f"Processed {len(datalist)} Subject objects")
        return subject_obj2hash
    
    def process_files(self):
        """Process File objects from actual CADETS E3 logs."""
        logging.info("Processing File objects")
        file_obj2hash = {}
        
        for file in tqdm(self.filelist, desc="Processing Files"):
            file_path = os.path.join(self.raw_data_path, file)
            if not os.path.exists(file_path):
                continue
                
            with open(file_path, "r") as f:
                for line in f:
                    if "Event" in line:
                        try:
                            # Parse actual CADETS E3 Event structure
                            data = json.loads(line)
                            event = data["datum"]["com.bbn.tc.schema.avro.cdm18.Event"]
                            
                            # Get predicate object UUID
                            predicate_obj = event.get("predicateObject")
                            if predicate_obj and "com.bbn.tc.schema.avro.cdm18.UUID" in predicate_obj:
                                object_uuid = predicate_obj["com.bbn.tc.schema.avro.cdm18.UUID"]
                                
                                # Get file path from predicateObjectPath
                                object_path = event.get("predicateObjectPath")
                                if object_path and "string" in object_path:
                                    file_path_str = object_path["string"]
                                    file_obj2hash[object_uuid] = file_path_str
                                else:
                                    file_obj2hash[object_uuid] = 'null'
                                    
                        except Exception as e:
                            continue
        
        # Store in database exactly like Kairos
        datalist = []
        for uuid, file_path_str in file_obj2hash.items():
            if len(uuid) != 64 and file_path_str != 'null':
                hash_id = self.stringtomd5(file_path_str)
                datalist.append([uuid, hash_id, file_path_str])
        
        if datalist:
            sql = "INSERT INTO file_node_table VALUES %s"
            ex.execute_values(self.cur, sql, datalist, page_size=10000)
            self.connect.commit()
        
        logging.info(f"Processed {len(datalist)} File objects")
        return file_obj2hash
    
    def build_node_mappings(self):
        """Build unified node mappings exactly like Kairos."""
        logging.info("Building node mappings")
        node_list = {}
        
        # Get file nodes
        self.cur.execute("SELECT * FROM file_node_table")
        file_records = self.cur.fetchall()
        file_uuid2hash = {}
        for record in file_records:
            uuid, hash_id, file_path = record
            node_list[hash_id] = ["file", file_path]
            file_uuid2hash[uuid] = hash_id
        
        # Get subject nodes
        self.cur.execute("SELECT * FROM subject_node_table")
        subject_records = self.cur.fetchall()
        subject_uuid2hash = {}
        for record in subject_records:
            uuid, hash_id, exec_path = record
            node_list[hash_id] = ["subject", exec_path]
            subject_uuid2hash[uuid] = hash_id
        
        # Get netflow nodes
        self.cur.execute("SELECT * FROM netflow_node_table")
        netflow_records = self.cur.fetchall()
        net_uuid2hash = {}
        for record in netflow_records:
            uuid, hash_id, src_addr, src_port, dst_addr, dst_port = record
            # Use destination for netflow property (like Kairos)
            node_property = f"{dst_addr}:{dst_port}"
            node_list[hash_id] = ["netflow", node_property]
            net_uuid2hash[uuid] = hash_id
        
        # Create node2id table exactly like Kairos
        node_list_database = []
        for index, (hash_id, (node_type, properties)) in enumerate(node_list.items()):
            node_list_database.append([hash_id, node_type, properties, index])
        
        if node_list_database:
            sql = "INSERT INTO node2id VALUES %s"
            ex.execute_values(self.cur, sql, node_list_database, page_size=10000)
            self.connect.commit()
        
        logging.info(f"Built mappings for {len(node_list)} nodes")
        return subject_uuid2hash, file_uuid2hash, net_uuid2hash
    
    def path2higlist(self, path: str) -> List[str]:
        """Convert path to hierarchical list exactly from Kairos."""
        l = []
        spl = path.strip().split('/')
        for i in spl:
            if len(l) != 0:
                l.append(l[-1] + '/' + i)
            else:
                l.append(i)
        return l
    
    def ip2higlist(self, ip: str) -> List[str]:
        """Convert IP to hierarchical list exactly from Kairos."""
        l = []
        spl = ip.strip().split('.')
        for i in spl:
            if len(l) != 0:
                l.append(l[-1] + '.' + i)
            else:
                l.append(i)
        return l
    
    def list2str(self, l: List[str]) -> str:
        """Convert list to string exactly from Kairos."""
        return ''.join(l)
    
    def get_or_generate_node_features(self):
        """Get cached node features or generate them once."""
        if self._cached_node_features is not None:
            logging.info(f"Using cached node features for {len(self._cached_node_features)} nodes")
            return self._cached_node_features, self._cached_nodeid2msg
        
        logging.info("Generating node features (first time - will be cached)")
        self._cached_node_features, self._cached_nodeid2msg = self.generate_node_features()
        self._features_generated = True
        logging.info(f"Node features cached successfully for {len(self._cached_node_features)} nodes")
        return self._cached_node_features, self._cached_nodeid2msg
    
    def generate_node_features(self):
        """Generate node features using exact Kairos hierarchical approach."""
        logging.info("Generating node features")
        
        # Get node mappings exactly like Kairos
        self.cur.execute("SELECT * FROM node2id ORDER BY index_id")
        rows = self.cur.fetchall()
        
        nodeid2msg = {}
        for row in rows:
            hash_id, node_type, properties, index_id = row
            nodeid2msg[hash_id] = index_id
            nodeid2msg[index_id] = {node_type: properties}
        
        # Generate hierarchical features exactly like Kairos
        node_msg_dic_list = []
        for i in tqdm(nodeid2msg.keys(), desc="Building hierarchical features"):
            if isinstance(i, int):
                if 'netflow' in nodeid2msg[i]:
                    higlist = ['netflow'] + self.ip2higlist(nodeid2msg[i]['netflow'])
                elif 'file' in nodeid2msg[i]:
                    higlist = ['file'] + self.path2higlist(nodeid2msg[i]['file'])
                elif 'subject' in nodeid2msg[i]:
                    higlist = ['subject'] + self.path2higlist(nodeid2msg[i]['subject'])
                else:
                    higlist = ['unknown']
                
                node_msg_dic_list.append(self.list2str(higlist))
        
        # Generate feature vectors using FeatureHasher exactly like Kairos
        node2higvec = []
        for feature_str in tqdm(node_msg_dic_list, desc="Feature hashing"):
            # FeatureHasher expects an iterable of iterables
            vec = self.fh_string.transform([[feature_str]]).toarray()
            node2higvec.append(vec)
        
        node2higvec = np.array(node2higvec).reshape([-1, 16])
        logging.info(f"Generated features for {len(node2higvec)} nodes")
        
        return node2higvec, nodeid2msg
    
    def process_events_and_build_graphs(self, subject_uuid2hash, file_uuid2hash, net_uuid2hash, nodeid2msg):
        """Process events and build temporal graphs exactly like Kairos with sliding windows and checkpoints."""
        logging.info("Processing events and building temporal graphs")
        
        # Ensure cache directory exists
        cache_dir = os.path.join(self.config.processed_data_path, 'day_graphs_cache')
        os.makedirs(cache_dir, exist_ok=True)
        
        # Check for existing graph building checkpoint
        graph_checkpoint_file = os.path.join(self.config.processed_data_path, 'checkpoints', 'graph_building_checkpoint.json')
        completed_days = []
        graphs = []
        checkpoint = {}
        
        if os.path.exists(graph_checkpoint_file):
            try:
                with open(graph_checkpoint_file, 'r') as f:
                    checkpoint = json.load(f)
                    completed_days = checkpoint.get('completed_days', [])
                    events_processed = checkpoint.get('events_processed', False)
                logging.info(f"Resuming graph building from checkpoint. Completed days: {completed_days}")
                
                # Load existing day graphs from cache
                for day in completed_days:
                    day_cache_file = os.path.join(cache_dir, f'day_{day}_graphs.pkl')
                    if os.path.exists(day_cache_file):
                        try:
                            with open(day_cache_file, 'rb') as f:
                                day_graphs = pickle.load(f)
                                graphs.extend(day_graphs)
                            logging.info(f"Loaded {len(day_graphs)} cached graphs for day {day}")
                        except Exception as e:
                            logging.warning(f"Failed to load cached graphs for day {day}: {e}")
                            completed_days.remove(day) if day in completed_days else None
                            
            except Exception as e:
                logging.warning(f"Failed to load graph building checkpoint: {e}")
                completed_days = []
                events_processed = False
        
        # Process events from logs and store in database (if not already done)
        if not checkpoint.get('events_processed', False):
            self._process_events_to_database(subject_uuid2hash, file_uuid2hash, net_uuid2hash, nodeid2msg)
            # Save checkpoint after events processing
            with open(graph_checkpoint_file, 'w') as f:
                json.dump({'events_processed': True, 'completed_days': []}, f)
            logging.info("Events processing checkpoint saved")
        else:
            logging.info("Events already processed, skipping to graph building")
        
        # Generate node features once at the beginning (will be cached for all subsequent calls)
        logging.info("Pre-generating node features for all temporal graphs")
        node_features, cached_nodeid2msg = self.get_or_generate_node_features()
        
        # Build temporal graphs using sliding windows (CADETS E3 is from April 2018)  
        # Attack timeline: 4/6 11:21, 4/11 15:08, 4/12 14:00, 4/13 09:04
        for day in range(1, 14):  # Days 1-13 for full CADETS E3 coverage
            if day in completed_days:
                logging.info(f"Day {day} already completed, skipping")
                continue
                
            day_graphs = self._build_sliding_windows_for_day(day, nodeid2msg)
            graphs.extend(day_graphs)
            completed_days.append(day)
            
            # Save day graphs to cache
            day_cache_file = os.path.join(cache_dir, f'day_{day}_graphs.pkl')
            try:
                with open(day_cache_file, 'wb') as f:
                    pickle.dump(day_graphs, f)
                logging.info(f"Day {day} graphs cached to {day_cache_file}")
            except Exception as e:
                logging.warning(f"Failed to cache day {day} graphs: {e}")
            
            # Save checkpoint after each day
            with open(graph_checkpoint_file, 'w') as f:
                json.dump({'events_processed': True, 'completed_days': completed_days}, f)
            logging.info(f"Day {day} (2018-04-{day:02d}): generated {len(day_graphs)} windows, checkpoint saved")
        
        # Clear checkpoint after successful completion
        if os.path.exists(graph_checkpoint_file):
            os.remove(graph_checkpoint_file)
            logging.info("Graph building checkpoint cleared")
        
        logging.info(f"Built {len(graphs)} temporal graphs total")
        return graphs
    
    def _process_events_to_database(self, subject_uuid2hash, file_uuid2hash, net_uuid2hash, nodeid2msg):
        """Process events from actual CADETS E3 logs exactly like Kairos."""
        logging.info("Processing events to database")
        
        def write_events_batch(datalist):
            if datalist:
                sql = "INSERT INTO event_table VALUES %s"
                ex.execute_values(self.cur, sql, datalist, page_size=10000)
                self.connect.commit()
        
        datalist = []
        total_events = 0
        
        for file in tqdm(self.filelist, desc="Processing events"):
            file_path = os.path.join(self.raw_data_path, file)
            if not os.path.exists(file_path):
                continue
            
            with open(file_path, "r") as f:
                for line in f:
                    if "Event" in line:
                        total_events += 1
                        
                        try:
                            # Parse actual CADETS E3 Event structure
                            data = json.loads(line)
                            event = data["datum"]["com.bbn.tc.schema.avro.cdm18.Event"]
                            
                            # Extract event information
                            event_type = event["type"]
                            timestamp = event["timestampNanos"]
                            
                            # Check if this is a valid edge type
                            if event_type not in self.include_edge_type:
                                continue
                            
                            # Get subject and object UUIDs
                            subject_uuid = event["subject"]["com.bbn.tc.schema.avro.cdm18.UUID"]
                            
                            predicate_obj = event.get("predicateObject")
                            if not predicate_obj or "com.bbn.tc.schema.avro.cdm18.UUID" not in predicate_obj:
                                continue
                            object_uuid = predicate_obj["com.bbn.tc.schema.avro.cdm18.UUID"]
                            
                            # Get hash IDs
                            subject_hash = subject_uuid2hash.get(subject_uuid)
                            object_hash = file_uuid2hash.get(object_uuid) or net_uuid2hash.get(object_uuid)
                            
                            if not subject_hash or not object_hash:
                                continue
                            
                            # Get node IDs
                            subject_id = nodeid2msg.get(subject_hash)
                            object_id = nodeid2msg.get(object_hash)
                            
                            if subject_id is None or object_id is None:
                                continue
                            
                            # Apply Kairos reverse logic for certain edge types
                            if event_type in self.edge_reversed:
                                src_hash, src_id = object_hash, object_id
                                dst_hash, dst_id = subject_hash, subject_id
                            else:
                                src_hash, src_id = subject_hash, subject_id
                                dst_hash, dst_id = object_hash, object_id
                            
                            datalist.append([src_hash, src_id, event_type, dst_hash, dst_id, timestamp])
                            
                            # Write batch when it gets large
                            if len(datalist) >= 50000:
                                write_events_batch(datalist)
                                datalist = []
                        
                        except Exception as e:
                            continue
        
        # Write remaining events
        write_events_batch(datalist)
        logging.info(f"Processed {total_events} total events")
    
    def _build_sliding_windows_for_day(self, day: int, nodeid2msg) -> List[TemporalData]:
        """Build overlapping 15-minute windows for a single day."""
        graphs = []
        
        # Generate node features once per day (cache will persist across windows)
        node_features, cached_nodeid2msg = self.get_or_generate_node_features()
        
        # Day start/end timestamps
        day_start = self.datetime_to_ns_time_US(f'2018-04-{day:02d} 00:00:00')
        day_end = self.datetime_to_ns_time_US(f'2018-04-{day+1:02d} 00:00:00')
        
        # 15-minute window size with 5-minute slide (3x overlap like Kairos)
        window_size_ns = self.time_window_ns  # 15 minutes
        slide_interval_ns = window_size_ns // 3  # 5-minute slide
        
        current_start = day_start
        window_count = 0
        
        while current_start + window_size_ns <= day_end:
            current_end = current_start + window_size_ns
            
            # Build graph for this 15-minute window (will use cached features)
            window_graph = self._build_window_graph(current_start, current_end, nodeid2msg)
            if window_graph is not None:
                graphs.append(window_graph)
                window_count += 1
            
            current_start += slide_interval_ns
        
        logging.info(f"Built {len(graphs)} sliding windows for day {day}")
        return graphs

    def _build_hourly_windows_for_day(self, day: int, nodeid2msg) -> List[TemporalData]:
        """Build 1-hour non-overlapping windows for a single day (for training data)."""
        graphs = []
        
        # Generate node features once per day (cache will persist across windows)
        node_features, cached_nodeid2msg = self.get_or_generate_node_features()
        
        # Day start/end timestamps
        day_start = self.datetime_to_ns_time_US(f'2018-04-{day:02d} 00:00:00')
        day_end = self.datetime_to_ns_time_US(f'2018-04-{day+1:02d} 00:00:00')
        
        # 30-minute window size (non-overlapping for training)
        window_size_ns = 30 * 60 * 1000000000  # 30 minutes in nanoseconds
        
        current_start = day_start
        window_count = 0
        
        while current_start + window_size_ns <= day_end:
            current_end = current_start + window_size_ns
            
            # Build graph for this 1-hour window
            window_graph = self._build_window_graph(current_start, current_end, nodeid2msg)
            if window_graph is not None:
                # Add window metadata for sequence generation
                window_graph.window_start = current_start
                window_graph.window_end = current_end
                window_graph.window_id = f"day_{day}_hour_{window_count}"
                graphs.append(window_graph)
                window_count += 1
            
            current_start += window_size_ns
        
        return graphs
    
    def _build_window_graph(self, start_timestamp: int, end_timestamp: int, nodeid2msg) -> Optional[TemporalData]:
        """Build temporal graph for a specific time window exactly like Kairos."""
        sql = """
        SELECT src_id, dst_id, relation_type, timestamp_rec 
        FROM event_table 
        WHERE timestamp_rec >= %s AND timestamp_rec < %s 
        ORDER BY timestamp_rec
        """
        self.cur.execute(sql, (start_timestamp, end_timestamp))
        events = self.cur.fetchall()
        
        if not events:
            return None
        
        # Convert to TemporalData format exactly like Kairos
        src = []
        dst = []
        t = []
        msg = []
        
        # Get node features (cached)
        node_features, _ = self.get_or_generate_node_features()
        
        # Generate edge type one-hot vectors exactly like Kairos
        rel_onehot = torch.nn.functional.one_hot(
            torch.arange(0, len(self.rel2id)), 
            num_classes=len(self.rel2id)
        )
        
        for src_id, dst_id, relation_type, timestamp in events:
            if relation_type not in self.rel2id:
                continue
            
            src.append(src_id)
            dst.append(dst_id)
            t.append(timestamp)
            
            # Create message vector exactly like Kairos: src_feat + rel_vec + dst_feat
            src_feat = node_features[src_id] if src_id < len(node_features) else np.zeros(16)
            dst_feat = node_features[dst_id] if dst_id < len(node_features) else np.zeros(16)
            rel_vec = rel_onehot[self.rel2id[relation_type] - 1].numpy()
            
            message_vec = np.concatenate([src_feat, rel_vec, dst_feat])
            msg.append(message_vec)
        
        if not src:
            return None
        
        # Create TemporalData object exactly like Kairos
        dataset = TemporalData()
        dataset.src = torch.tensor(src, dtype=torch.long)
        dataset.dst = torch.tensor(dst, dtype=torch.long)
        dataset.t = torch.tensor(t, dtype=torch.long)
        dataset.msg = torch.tensor(np.array(msg), dtype=torch.float)
        
        return dataset
    
    def _build_daily_graph(self, day: int, nodeid2msg) -> Optional[TemporalData]:
        """Build temporal graph for a specific day exactly like Kairos."""
        # CADETS E3 actual timestamps are from April 2018
        start_timestamp = self.datetime_to_ns_time_US(f'2018-04-{day:02d} 00:00:00')
        end_timestamp = self.datetime_to_ns_time_US(f'2018-04-{day+1:02d} 00:00:00')
        
        sql = """
        SELECT src_id, dst_id, relation_type, timestamp_rec 
        FROM event_table 
        WHERE timestamp_rec >= %s AND timestamp_rec < %s 
        ORDER BY timestamp_rec
        """
        self.cur.execute(sql, (start_timestamp, end_timestamp))
        events = self.cur.fetchall()
        
        if not events:
            logging.warning(f"No events found for day {day}")
            return None
        
        logging.info(f"Day {day}: {len(events)} events")
        
        # Convert to TemporalData format exactly like Kairos
        src = []
        dst = []
        t = []
        msg = []
        
        # Get node features (cached)
        node_features, _ = self.get_or_generate_node_features()
        
        # Generate edge type one-hot vectors exactly like Kairos
        rel_onehot = torch.nn.functional.one_hot(
            torch.arange(0, len(self.rel2id)), 
            num_classes=len(self.rel2id)
        )
        
        for src_id, dst_id, relation_type, timestamp in events:
            if relation_type not in self.rel2id:
                continue
            
            src.append(src_id)
            dst.append(dst_id)
            t.append(timestamp)
            
            # Create message vector exactly like Kairos: src_feat + rel_vec + dst_feat
            src_feat = node_features[src_id] if src_id < len(node_features) else np.zeros(16)
            dst_feat = node_features[dst_id] if dst_id < len(node_features) else np.zeros(16)
            rel_vec = rel_onehot[self.rel2id[relation_type] - 1].numpy()
            
            message_vec = np.concatenate([src_feat, rel_vec, dst_feat])
            msg.append(message_vec)
        
        if not src:
            return None
        
        # Create TemporalData object exactly like Kairos
        dataset = TemporalData()
        dataset.src = torch.tensor(src, dtype=torch.long)
        dataset.dst = torch.tensor(dst, dtype=torch.long)
        dataset.t = torch.tensor(t, dtype=torch.long)
        dataset.msg = torch.tensor(np.array(msg), dtype=torch.float)
        
        return dataset
    
    def build_kairos_style_graphs(self, mode: str = 'train') -> List[TemporalData]:
        """Build graphs following original KAIROS methodology.
        
        Args:
            mode: 'train' for daily windows (days 2-4), 'test' for sliding windows (days 6-7)
        """
        logging.info(f"Building KAIROS-style graphs for {mode} mode")
        
        # Initialize database
        self.init_database()
        
        # Load node mappings
        self.cur.execute("SELECT hash_id, node_type, properties, index_id FROM node2id ORDER BY index_id")
        rows = self.cur.fetchall()
        
        nodeid2msg = {}
        for hash_id, node_type, properties, index_id in rows:
            nodeid2msg[index_id] = {node_type: properties}
        
        logging.info(f"Loaded {len(nodeid2msg)} nodes from database")
        
        # Build graphs based on mode
        if mode == 'train':
            # Updated training: 1-hour time windows for days 2-4
            return self._build_training_time_windows(nodeid2msg)
        elif mode == 'test':
            # KAIROS testing: 15-minute sliding windows for days 6-7  
            return self._build_testing_graphs(nodeid2msg)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'train' or 'test'")
    
    def _build_training_time_windows(self, nodeid2msg) -> List[TemporalData]:
        """Build training graphs using 1-hour time windows."""
        train_days = [2, 3, 4]  # April 2-4, 2018
        all_graphs = []
        
        for day in train_days:
            logging.info(f"Building 1-hour time windows for day {day}")
            day_graphs = self._build_hourly_windows_for_day(day, nodeid2msg)
            all_graphs.extend(day_graphs)
            logging.info(f"Day {day}: generated {len(day_graphs)} time windows")
        
        logging.info(f"Total training time windows: {len(all_graphs)}")
        return all_graphs
    
    def _build_training_graphs(self, nodeid2msg) -> List[TemporalData]:
        """Build training graphs using daily windows (KAIROS style) - DEPRECATED."""
        train_days = [2, 3, 4]  # April 2-4, 2018 (original KAIROS)
        training_graphs = []
        
        for day in train_days:
            logging.info(f"Building daily graph for training day {day}")
            daily_graph = self._build_daily_graph(day, nodeid2msg)
            if daily_graph is not None:
                training_graphs.append(daily_graph)
                logging.info(f"Training day {day}: {len(daily_graph.src)} edges")
        
        logging.info(f"Built {len(training_graphs)} training graphs")
        return training_graphs
    
    def _build_testing_graphs(self, nodeid2msg) -> List[TemporalData]:
        """Build testing graphs using 15-minute sliding windows (KAIROS style)."""
        test_days = [6, 7]  # April 6-7, 2018 (original KAIROS)
        testing_graphs = []
        
        for day in test_days:
            logging.info(f"Building sliding windows for test day {day}")
            day_graphs = self._build_sliding_windows_for_day(day, nodeid2msg)
            testing_graphs.extend(day_graphs)
            logging.info(f"Test day {day}: {len(day_graphs)} windows")
        
        logging.info(f"Built {len(testing_graphs)} testing graphs")
        return testing_graphs

    def process_all_data(self) -> List[TemporalData]:
        """Complete Kairos-style preprocessing pipeline."""
        logging.info("Starting complete Kairos-style preprocessing")
        
        # Initialize database
        self.init_database()
        
        # Process all node types exactly like Kairos
        self.process_netflow()
        self.process_subjects()
        self.process_files()
        
        # Build mappings exactly like Kairos
        subject_uuid2hash, file_uuid2hash, net_uuid2hash = self.build_node_mappings()
        
        # Generate features exactly like Kairos (cached)
        node2higvec, nodeid2msg = self.get_or_generate_node_features()
        
        # Process events and build graphs exactly like Kairos
        graphs = self.process_events_and_build_graphs(
            subject_uuid2hash, file_uuid2hash, net_uuid2hash, nodeid2msg
        )
        
        logging.info("Kairos-style preprocessing completed")
        return graphs