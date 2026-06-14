"""
melek_memory.py
================================================================================
MELEK • 20x Bilişsel Hipokampüs ve Knowledge Graph Katmanı
================================================================================

Bu modül, "Melek" yapay zeka asistanının kalıcı hafıza altyapısıdır. İnsan
beyninin hipokampüs ve neokorteks döngüsünü taklit eder. Harici hiçbir vektör
veritabanı (ChromaDB, FAISS, Pinecone, Weaviate vb.) kullanmaz; tamamen saf
Python ve SQLite'ın endüstriyel FTS5 sanal tablo motoru üzerine kuruludur.

Mimari Bileşenler (20x)
--------------------------------------------------------------------------------
[01] Çift Katmanlı Bellek
       - Working Memory    : RAM (LRU + basınç göstergesi)
       - Episodic Memory   : SQLite + FTS5 sanal indeksi

[02] Predictive Prefetching
       - Günün saatine ve kategoriye göre pasif önyükleme

[03] Ebbinghaus Unutma Eğrisi
       - R(t) = exp(-t/S) ile BM25 skorunun çarpımsal zayıflatılması

[04] Time-Ranged FTS5
       - timestamp BETWEEN ? AND ? ile tarih pencereli tarama

[05] Çelişki Avcısı (Self-Correcting Truth Engine)
       - SPO üçlüleri. Aynı (subject, predicate) için zıt bilgi
         geldiğinde eskiyi silmeden [DEPRECATED]/[CHANGED_MIND] etiketi.

[06] N-Boyutlu Konsept Ağı (Co-occurrence Knowledge Graph)
       - concept_graph tablosu, BFS ile tohum konsept genişletme,
         FTS5 sorgu zenginleştirme.

[07] Holografik Context Builder
       - core_facts + top-K episodic + related_concepts + working_memory
         -> devasa JSON payload

[08] Mood Ledger
       - session bazlı duygu etiketi takibi

[09] Async Dream Mode
       - Arka plan thread'i; budama, VACUUM, ANALYZE, çürüme logu temizliği

[10] OOP, dataclass, context manager, logging, type hints

Yazar: Melek Core Team
Lisans: MIT
Python: 3.9+
Bağımlılık: sadece stdlib (sqlite3, asyncio, threading, dataclasses, ...)
================================================================================
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ==============================================================================
# LOGGER
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("MelekMemory")


# ==============================================================================
# VERİ YAPILARI (dataclass)
# ==============================================================================
@dataclass
class Memory:
    """Tek bir anının RAM'deki in-memory temsili."""
    id: int
    content: str
    category: str
    tags: List[str]
    mood: str
    timestamp: float
    importance: float
    session_id: Optional[str] = None
    access_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CoreFact:
    """Bir bilgi üçlüsü (Subject - Predicate - Object)."""
    id: int
    subject: str
    predicate: str
    object: str
    confidence: float
    status: str  # ACTIVE / DEPRECATED / CHANGED_MIND
    created_at: float
    updated_at: float
    evidence_memory_id: Optional[int] = None
    superseded_by: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ContextPayload:
    """LLM'e gönderilecek holografik bağlam objesi."""
    query: str
    generated_at: str
    session: Dict[str, Any]
    core_facts: List[Dict[str, Any]]
    episodic_memories: List[Dict[str, Any]]
    related_concepts: List[Dict[str, Any]]
    working_memory: List[Dict[str, Any]]
    stats: Dict[str, Any]

    def to_json(self, indent: int = 2, ensure_ascii: bool = False) -> str:
        return json.dumps(asdict(self), indent=indent, ensure_ascii=ensure_ascii)


# ==============================================================================
# ANA SINIF: MelekCognitiveMemory
# ==============================================================================
class MelekCognitiveMemory:
    """
    Melek'in 20x bilişsel bellek yöneticisi.

    Tüm zorunlu mimari bileşenleri (FTS5, Ebbinghaus, Konsept Ağı, Çelişki
    Avcısı, Mood Ledger, Holografik Context, Dream Mode) tek bir OOP
    sınıfında toplar.
    """

    # --------------------------------------------------------------------------
    # Sınıf sabitleri (yapılandırılabilir)
    # --------------------------------------------------------------------------
    DEFAULT_DB_PATH = "melek_beyin.db"
    WORKING_MEMORY_LIMIT = 32
    CONSOLIDATION_THRESHOLD = 0.85
    HALF_LIFE_HOURS = 168.0          # Ebbinghaus yarı ömrü (~1 hafta)
    DREAM_INTERVAL_SEC = 1800        # 30 dakika
    CONCEPT_PRUNE_THRESHOLD = 1.0
    CONTEXT_TOP_K = 3
    DEFAULT_TIME_OF_DAY_BUCKETS = ("sabah", "öğlen", "akşam", "gece")

    # Konsept çıkarımında kullanılacak durak sözcükler (TR + EN)
    STOPWORDS = frozenset({
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "is", "are", "was", "were", "be",
        "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might", "must",
        "shall", "can", "this", "that", "these", "those", "i", "you",
        "he", "she", "it", "we", "they", "me", "him", "her", "us",
        "them", "my", "your", "his", "its", "our", "their", "what",
        "which", "who", "whom", "am", "as", "so", "if", "then",
        "bir", "bu", "şu", "ve", "ile", "için", "ama", "ancak",
        "ya", "da", "de", "ki", "mi", "mı", "mu", "mü", "ben",
        "sen", "o", "biz", "siz", "onlar", "ne", "nasıl", "niçin",
        "neden", "çok", "az", "daha", "en", "şey", "şeyi", "kadar",
        "sonra", "önce", "gibi", "her", "şimdi", "burada", "orada",
    })

    # Zıtlık belirteçleri (Çelişki Avcısı için)
    NEGATION_TOKENS = ("not", "no", "never", "değil", "hayır", "asla", "yok", "tür")

    # ==========================================================================
    # YAŞAM DÖNGÜSÜ
    # ==========================================================================
    def __init__(
        self,
        db_path: Optional[str] = None,
        auto_dream: bool = True,
        working_memory_limit: int = WORKING_MEMORY_LIMIT,
        half_life_hours: float = HALF_LIFE_HOURS,
        dream_interval_sec: int = DREAM_INTERVAL_SEC,
    ) -> None:
        """
        Args:
            db_path: SQLite veritabanı dosya yolu.
            auto_dream: True ise arka planda dream mode thread'i başlatılır.
            working_memory_limit: Working memory kapasitesi.
            half_life_hours: Ebbinghaus yarı ömrü (saat).
            dream_interval_sec: Dream mode periyodu (saniye).
        """
        self.db_path = db_path or self.DEFAULT_DB_PATH
        self.auto_dream = auto_dream
        self.WORKING_MEMORY_LIMIT = working_memory_limit
        self.HALF_LIFE_HOURS = half_life_hours
        self.DREAM_INTERVAL_SEC = dream_interval_sec

        # ---- Working Memory (RAM) ----
        self._working_memory: List[Memory] = []
        self._working_memory_pressure: float = 0.0

        # ---- Oturum durumu ----
        self._current_session_id: Optional[str] = None
        self._current_mood: str = "neutral"

        # ---- Dream mode thread kontrolü ----
        self._dream_thread: Optional[threading.Thread] = None
        self._dream_stop_event = threading.Event()
        self._dream_lock = threading.Lock()

        # ---- Konsept cache ----
        self._concept_cache: Dict[str, List[Tuple[str, float]]] = {}
        self._cache_dirty: bool = True

        # ---- Veritabanını kur ----
        self._init_db()

        # ---- Dream mode başlat ----
        if self.auto_dream:
            self._start_dream_mode()

        logger.info(
            "🧠 Melek Bilişsel Bellek hazır. "
            f"DB='{self.db_path}' • WM kapasitesi={working_memory_limit} • "
            f"Ebbinghaus S={half_life_hours}h"
        )

    # ==========================================================================
    # VERİTABANI KURULUMU
    # ==========================================================================
    def _init_db(self) -> None:
        """Tüm tabloları, FTS5 sanal indeksini ve trigger'ları kurar."""
        with self._connect() as conn:
            # ---- FTS5 desteğini doğrula ----
            try:
                conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(x)")
                conn.execute("DROP TABLE _fts5_probe")
            except sqlite3.OperationalError as e:
                raise RuntimeError(
                    "Bu SQLite derlemesi FTS5 sanal tablo motorunu içermiyor. "
                    f"melek_memory çalışamaz. Hata: {e}"
                ) from e

            # ---- Performans PRAGMA'ları (M.2 SSD için optimize) ----
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA mmap_size=268435456")      # 256 MB
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA cache_size=-65536")        # 64 MB page cache

            # ---- 1) Episodic Memory ana tablosu ----
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_memory (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    content       TEXT    NOT NULL,
                    category      TEXT    NOT NULL DEFAULT 'general',
                    tags          TEXT    NOT NULL DEFAULT '[]',
                    mood          TEXT    NOT NULL DEFAULT 'neutral',
                    importance    REAL    NOT NULL DEFAULT 0.5,
                    session_id    TEXT,
                    timestamp     REAL    NOT NULL,
                    created_at    REAL    NOT NULL,
                    last_access   REAL    NOT NULL DEFAULT 0,
                    access_count  INTEGER NOT NULL DEFAULT 0,
                    is_summary    INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_episodic_ts "
                "ON episodic_memory(timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_episodic_cat "
                "ON episodic_memory(category)"
            )

            # ---- 2) FTS5 sanal tablosu (contentless mirror) ----
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS episodic_memory_fts
                USING fts5(
                    content,
                    category,
                    tags,
                    content='episodic_memory',
                    content_rowid='id',
                    tokenize='unicode61 remove_diacritics 2'
                )
                """
            )

            # ---- FTS5 senkron trigger'ları ----
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS episodic_ai
                AFTER INSERT ON episodic_memory
                BEGIN
                    INSERT INTO episodic_memory_fts(rowid, content, category, tags)
                    VALUES (new.id, new.content, new.category, new.tags);
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS episodic_ad
                AFTER DELETE ON episodic_memory
                BEGIN
                    INSERT INTO episodic_memory_fts(
                        episodic_memory_fts, rowid, content, category, tags
                    ) VALUES ('delete', old.id, old.content, old.category, old.tags);
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS episodic_au
                AFTER UPDATE ON episodic_memory
                BEGIN
                    INSERT INTO episodic_memory_fts(
                        episodic_memory_fts, rowid, content, category, tags
                    ) VALUES ('delete', old.id, old.content, old.category, old.tags);
                    INSERT INTO episodic_memory_fts(rowid, content, category, tags)
                    VALUES (new.id, new.content, new.category, new.tags);
                END
                """
            )

            # ---- 3) Core Facts (Subject - Predicate - Object) ----
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS core_facts (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject             TEXT    NOT NULL,
                    predicate           TEXT    NOT NULL,
                    object              TEXT    NOT NULL,
                    confidence          REAL    NOT NULL DEFAULT 1.0,
                    status              TEXT    NOT NULL DEFAULT 'ACTIVE',
                    created_at          REAL    NOT NULL,
                    updated_at          REAL    NOT NULL,
                    evidence_memory_id  INTEGER,
                    superseded_by       INTEGER
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_core_facts_sp "
                "ON core_facts(subject, predicate, status)"
            )

            # ---- 4) Concept Graph (co-occurrence) ----
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS concept_graph (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    source          TEXT    NOT NULL,
                    target          TEXT    NOT NULL,
                    weight          REAL    NOT NULL DEFAULT 1.0,
                    co_occurrences  INTEGER NOT NULL DEFAULT 1,
                    last_seen       REAL    NOT NULL,
                    UNIQUE(source, target)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_concept_src ON concept_graph(source)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_concept_tgt ON concept_graph(target)"
            )

            # ---- 5) Sessions (mood ledger) ----
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id        TEXT PRIMARY KEY,
                    started_at        REAL NOT NULL,
                    ended_at          REAL,
                    mood              TEXT NOT NULL DEFAULT 'neutral',
                    interaction_count INTEGER NOT NULL DEFAULT 0,
                    metadata          TEXT NOT NULL DEFAULT '{}'
                )
                """
            )

            # ---- 6) Memory metadata (key-value) ----
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_meta (
                    key        TEXT PRIMARY KEY,
                    value      TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

            # ---- 7) Decay log (Ebbinghaus gözlem kaydı) ----
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decay_log (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id     INTEGER NOT NULL,
                    old_strength  REAL    NOT NULL,
                    new_strength  REAL    NOT NULL,
                    timestamp     REAL    NOT NULL
                )
                """
            )

            conn.commit()
            logger.debug("Şema + FTS5 + trigger'lar başarıyla kuruldu.")

    @contextmanager
    def _connect(self):
        """Context-manager'lı, performans PRAGMA'ları uygulanmış bağlantı."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            # Her bağlantı için kısa PRAGMA'lar
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=30000")
            yield conn
        finally:
            conn.close()

    # ==========================================================================
    # OTURUM YÖNETİMİ (Mood Ledger)
    # ==========================================================================
    def start_session(self, mood: str = "neutral", metadata: Optional[Dict] = None) -> str:
        """Yeni bir oturum açar ve duygu etiketini atar."""
        sid = self._generate_session_id()
        self._current_session_id = sid
        self._current_mood = mood
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions(session_id, started_at, mood, metadata) "
                "VALUES (?, ?, ?, ?)",
                (sid, time.time(), mood, json.dumps(metadata or {}, ensure_ascii=False)),
            )
            conn.commit()
        logger.info(f"🟢 Oturum başlatıldı: {sid} • mood={mood}")
        return sid

    def end_session(self) -> None:
        """Aktif oturumu sonlandırır."""
        if not self._current_session_id:
            return
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at=? WHERE session_id=?",
                (time.time(), self._current_session_id),
            )
            conn.commit()
        logger.info(f"🔴 Oturum sonlandı: {self._current_session_id}")
        self._current_session_id = None

    def set_mood(self, mood: str) -> None:
        """Aktif oturumun duygu etiketini günceller."""
        self._current_mood = mood
        if self._current_session_id:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE sessions SET mood=? WHERE session_id=?",
                    (mood, self._current_session_id),
                )
                conn.commit()

    def _generate_session_id(self) -> str:
        """Benzersiz, kısa oturum kimliği üretir."""
        seed = f"{time.time()}_{os.getpid()}_{os.urandom(8).hex()}"
        return hashlib.sha256(seed.encode()).hexdigest()[:16]

    # ==========================================================================
    # WORKING MEMORY (RAM KATMANI)
    # ==========================================================================
    def _add_to_working(self, memory: Memory) -> None:
        """Bir anıyı working memory'ye ekler (LRU semantiği)."""
        # Duplicate engelle
        self._working_memory = [m for m in self._working_memory if m.id != memory.id]
        self._working_memory.append(memory)
        self._working_memory_pressure = len(self._working_memory) / self.WORKING_MEMORY_LIMIT

        # Basınç eşiği aşıldıysa konsolidasyon tetikle
        if self._working_memory_pressure >= self.CONSOLIDATION_THRESHOLD:
            self._consolidate_working_memory()

    def _consolidate_working_memory(self) -> None:
        """
        Working memory dolduğunda en eski %25'ini özetleyerek
        diske (episodic_memory) sıkıştırır.
        """
        threshold_count = int(self.WORKING_MEMORY_LIMIT * self.CONSOLIDATION_THRESHOLD)
        if len(self._working_memory) < threshold_count:
            return

        keep_count = max(1, int(self.WORKING_MEMORY_LIMIT * 0.75))
        if len(self._working_memory) <= keep_count:
            return

        to_consolidate = self._working_memory[: len(self._working_memory) - keep_count]
        self._working_memory = self._working_memory[-keep_count:]
        self._working_memory_pressure = len(self._working_memory) / self.WORKING_MEMORY_LIMIT

        if not to_consolidate:
            return

        logger.info(f"📦 Working memory konsolidasyonu: {len(to_consolidate)} anı özetleniyor...")

        # Özet içeriği
        summary_body = " | ".join(m.content for m in to_consolidate)[:480]
        merged_tags = sorted({t for m in to_consolidate for t in m.tags})[:24]
        avg_importance = sum(m.importance for m in to_consolidate) / len(to_consolidate)
        summary_content = f"[SUMMARY of {len(to_consolidate)} items] {summary_body}"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodic_memory(
                    content, category, tags, mood, importance,
                    session_id, timestamp, created_at, last_access, is_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    summary_content,
                    "consolidated",
                    json.dumps(merged_tags, ensure_ascii=False),
                    self._current_mood,
                    min(1.0, avg_importance),
                    self._current_session_id,
                    time.time(),
                    time.time(),
                    time.time(),
                ),
            )
            conn.commit()

        self._cache_dirty = True
        logger.info(
            f"📦 Konsolidasyon tamamlandı. Yeni basınç={self._working_memory_pressure:.2f}"
        )

    def get_working_memory(self) -> List[Dict[str, Any]]:
        """Working memory'nin şu anki içeriğini sözlük listesi olarak döner."""
        return [m.to_dict() for m in self._working_memory]

    def clear_working_memory(self) -> None:
        """Working memory'yi boşaltır (debug/test amaçlı)."""
        self._working_memory.clear()
        self._working_memory_pressure = 0.0

    # ==========================================================================
    # ANA OPERASYON: remember()
    # ==========================================================================
    def remember(
        self,
        content: str,
        category: str = "general",
        tags: Optional[Sequence[str]] = None,
        mood: Optional[str] = None,
        importance: float = 0.5,
        sp_facts: Optional[Sequence[Tuple[str, str, str]]] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        """
        Yeni bir anıyı hem RAM (working) hem de SQLite (episodic) katmanına
        yazar. İsteğe bağlı olarak SPO üçlülerini de mühürler.

        Args:
            content: Anı metni.
            category: Kategori (user_preference, task, chitchat, ...).
            tags: Etiket listesi.
            mood: Duygu etiketi (None ise oturumunki kullanılır).
            importance: 0.0 - 1.0 arası önem skoru.
            sp_facts: (subject, predicate, object) üçlüleri.
            timestamp: Özel zaman damgası (test/geri-çekim için).

        Returns:
            Eklenen anının ID'si.
        """
        if not content or not content.strip():
            raise ValueError("Anı içeriği boş olamaz.")

        tags = list(tags or [])
        mood = mood or self._current_mood
        now = time.time() if timestamp is None else float(timestamp)

        # 1) Episodic tabloya yaz
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodic_memory(
                    content, category, tags, mood, importance,
                    session_id, timestamp, created_at, last_access
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    content,
                    category,
                    json.dumps(tags, ensure_ascii=False),
                    mood,
                    float(importance),
                    self._current_session_id,
                    now,
                    now,
                    now,
                ),
            )
            memory_id = cur.lastrowid

            # 2) Core fact'leri de mühürle (Çelişki Avcısı burada tetiklenir)
            if sp_facts:
                for subj, pred, obj in sp_facts:
                    self._learn_fact(
                        subject=subj,
                        predicate=pred,
                        obj=obj,
                        confidence=float(importance),
                        evidence_memory_id=memory_id,
                        conn=conn,
                    )

            # 3) Oturum etkileşim sayacı
            if self._current_session_id:
                conn.execute(
                    "UPDATE sessions SET interaction_count = interaction_count + 1 "
                    "WHERE session_id = ?",
                    (self._current_session_id,),
                )

            conn.commit()

        # 4) Working memory'ye ekle
        memory = Memory(
            id=memory_id,
            content=content,
            category=category,
            tags=tags,
            mood=mood,
            timestamp=now,
            importance=float(importance),
            session_id=self._current_session_id,
        )
        self._add_to_working(memory)

        # 5) Konsept ağını güçlendir
        concepts = self._extract_concepts(content)
        if len(concepts) >= 2:
            self._strengthen_concepts(concepts)

        # 6) Decay log kaydı (gözlem amaçlı)
        if timestamp is None:
            self._log_decay(memory_id, 1.0, 1.0)

        self._cache_dirty = True
        logger.debug(f"✍️  Anı #{memory_id} yazıldı: {content[:60]}...")
        return memory_id

    # ==========================================================================
    # ÇELİŞKİ AVCISI (Self-Correcting Truth Engine)
    # ==========================================================================
    def _learn_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float = 1.0,
        evidence_memory_id: Optional[int] = None,
        conn: Optional[sqlite3.Connection] = None,
    ) -> int:
        """
        Subject-Predicate-Object üçlüsünü core_facts'a yazar. Aynı
        (subject, predicate) için zıt bilgi gelirse eskiyi DEPRECATED
        veya CHANGED_MIND olarak etiketler, yeniyi ACTIVE yapar.
        """
        own_conn = conn is None
        if own_conn:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row

        try:
            now = time.time()
            subj_n = self._normalize(subject)
            pred_n = self._normalize(predicate)
            obj_n = self._normalize(obj)

            # Aynı (s,p) için aktif kayıtlar
            cur = conn.execute(
                "SELECT * FROM core_facts "
                "WHERE subject = ? AND predicate = ? AND status = 'ACTIVE' "
                "ORDER BY updated_at DESC",
                (subj_n, pred_n),
            )
            existing = cur.fetchall()

            # Aynı bilgi zaten varsa confidence güncelle
            for row in existing:
                if self._normalize(row["object"]) == obj_n:
                    new_conf = min(1.0, float(row["confidence"]) + 0.05)
                    conn.execute(
                        "UPDATE core_facts SET confidence=?, updated_at=?, "
                        "evidence_memory_id = COALESCE(?, evidence_memory_id) "
                        "WHERE id=?",
                        (new_conf, now, evidence_memory_id, row["id"]),
                    )
                    return int(row["id"])

            # Çelişki tespiti: mevcut aktif bilgi varsa ve zıtsa
            for row in existing:
                old_obj_n = self._normalize(row["object"])
                if old_obj_n == obj_n:
                    continue
                if self._is_consistent_extension(old_obj_n, obj_n):
                    # Uzatma, çelişki değil
                    continue
                status = (
                    "CHANGED_MIND"
                    if self._is_reversal(old_obj_n, obj_n)
                    else "DEPRECATED"
                )
                conn.execute(
                    "UPDATE core_facts SET status=?, updated_at=? WHERE id=?",
                    (status, now, row["id"]),
                )
                logger.info(
                    f"⚠️  ÇELİŞKİ AVCISI: {subj_n} / {pred_n}  "
                    f"'{old_obj_n}' -> '{obj_n}'  "
                    f"(#{row['id']} -> {status})"
                )

            # Yeni gerçeği mühürle
            cur = conn.execute(
                """
                INSERT INTO core_facts(
                    subject, predicate, object, confidence,
                    status, created_at, updated_at, evidence_memory_id
                ) VALUES (?, ?, ?, ?, 'ACTIVE', ?, ?, ?)
                """,
                (subj_n, pred_n, obj_n, float(confidence),
                 now, now, evidence_memory_id),
            )
            new_id = int(cur.lastrowid)

            # superseded_by işaretlemeleri
            for row in existing:
                if self._normalize(row["object"]) != obj_n and not self._is_consistent_extension(
                    self._normalize(row["object"]), obj_n
                ):
                    conn.execute(
                        "UPDATE core_facts SET superseded_by=? WHERE id=?",
                        (new_id, row["id"]),
                    )

            if own_conn:
                conn.commit()
            return new_id
        finally:
            if own_conn:
                conn.close()

    def learn_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float = 1.0,
        evidence_memory_id: Optional[int] = None,
    ) -> int:
        """Public API: Tek başına SPO üçlüsü öğrenmek için."""
        return self._learn_fact(subject, predicate, obj, confidence, evidence_memory_id)

    @staticmethod
    def _is_consistent_extension(old_val: str, new_val: str) -> bool:
        """Yeni değer eskiyi genişletiyor mu? (örn: 'kırmızı' -> 'kırmızı spor araba')"""
        if not old_val or not new_val:
            return False
        return old_val in new_val or new_val in old_val

    @staticmethod
    def _is_reversal(old_val: str, new_val: str) -> bool:
        """Değer zıt yöne döndü mü? (sevmek -> sevmemek)"""
        negators = MelekCognitiveMemory.NEGATION_TOKENS
        old_neg = any(n in old_val.lower().split() for n in negators)
        new_neg = any(n in new_val.lower().split() for n in negators)
        return old_neg != new_neg

    # ---- Fact sorgulama ----
    def get_active_facts(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Aktif core fact'leri döner."""
        with self._connect() as conn:
            sql = "SELECT * FROM core_facts WHERE status='ACTIVE'"
            params: List[Any] = []
            if subject:
                sql += " AND subject=?"
                params.append(self._normalize(subject))
            if predicate:
                sql += " AND predicate=?"
                params.append(self._normalize(predicate))
            sql += " ORDER BY confidence DESC, updated_at DESC LIMIT ?"
            params.append(int(limit))
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_fact_history(self, subject: str, predicate: str) -> List[Dict[str, Any]]:
        """Bir (subject, predicate) çiftinin tüm tarihçesi (DEPRECATED dahil)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM core_facts WHERE subject=? AND predicate=? "
                "ORDER BY created_at ASC",
                (self._normalize(subject), self._normalize(predicate)),
            ).fetchall()
        return [dict(r) for r in rows]

    # ==========================================================================
    # KONSEPT AĞI (N-Boyutlu Co-occurrence Knowledge Graph)
    # ==========================================================================
    def _extract_concepts(self, text: str) -> List[str]:
        """Metinden stopword'leri çıkararak konsept listesi üretir."""
        if not text:
            return []
        # Basit unicode-aware tokenizasyon
        tokens = re.findall(r"\b\w{2,}\b", text.lower(), flags=re.UNICODE)
        return [t for t in tokens if t not in self.STOPWORDS and not t.isdigit()]

    def _strengthen_concepts(self, concepts: Iterable[str], boost: float = 1.0) -> None:
        """Bir konsept kümesinin tüm ikili kombinasyonlarının ağırlığını artırır."""
        unique = sorted({c for c in concepts if c})
        if len(unique) < 2:
            return
        now = time.time()
        with self._connect() as conn:
            for i, a in enumerate(unique):
                for b in unique[i + 1:]:
                    conn.execute(
                        """
                        INSERT INTO concept_graph(
                            source, target, weight, co_occurrences, last_seen
                        ) VALUES (?, ?, ?, 1, ?)
                        ON CONFLICT(source, target) DO UPDATE SET
                            weight = weight + ?,
                            co_occurrences = co_occurrences + 1,
                            last_seen = ?
                        """,
                        (a, b, boost, now, boost, now),
                    )
            conn.commit()
        self._cache_dirty = True

    def link_concepts(self, concept_a: str, concept_b: str, weight: float = 1.0) -> bool:
        """Manuel olarak iki konsepti bağlar (güçlendirir)."""
        a, b = sorted([concept_a.lower().strip(), concept_b.lower().strip()])
        if a == b or not a or not b:
            return False
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO concept_graph(
                        source, target, weight, co_occurrences, last_seen
                    ) VALUES (?, ?, ?, 1, ?)
                    ON CONFLICT(source, target) DO UPDATE SET
                        weight = weight + ?,
                        last_seen = ?
                    """,
                    (a, b, weight, time.time(), weight, time.time()),
                )
                conn.commit()
            self._cache_dirty = True
            return True
        except sqlite3.Error as e:
            logger.error(f"link_concepts hatası: {e}")
            return False

    def get_related_concepts(
        self,
        seed: str,
        depth: int = 1,
        min_weight: float = 0.0,
        top_k: int = 10,
    ) -> List[Tuple[str, float]]:
        """
        Bir seed konseptten başlayarak ağ üzerinde BFS yapar.
        Derinlik arttıkça ağırlıklar birikerek ilerler.
        """
        seed_n = seed.lower().strip()
        if not seed_n:
            return []
        visited: set = {seed_n}
        current_layer: Dict[str, float] = {seed_n: 0.0}
        accumulated: Dict[str, float] = defaultdict(float)

        for _ in range(max(1, depth)):
            next_layer: Dict[str, float] = defaultdict(float)
            with self._connect() as conn:
                for concept, acc_w in current_layer.items():
                    rows = conn.execute(
                        "SELECT source, target, weight FROM concept_graph "
                        "WHERE (source=? OR target=?) AND weight>=?",
                        (concept, concept, min_weight),
                    ).fetchall()
                    for r in rows:
                        neighbor = r["target"] if r["source"] == concept else r["source"]
                        if neighbor in visited:
                            continue
                        next_layer[neighbor] += float(r["weight"]) + acc_w
                        accumulated[neighbor] += float(r["weight"]) + acc_w
            visited.update(next_layer.keys())
            current_layer = dict(next_layer)
            if not current_layer:
                break

        ordered = sorted(accumulated.items(), key=lambda x: x[1], reverse=True)
        return ordered[:top_k]

    def expand_query(
        self, query_concepts: Sequence[str], max_expand: int = 5
    ) -> List[str]:
        """Konsept ağından yararlanarak sorguyu zenginleştirir."""
        expanded = set(c.lower() for c in query_concepts if c)
        for c in list(expanded):
            for neighbor, _ in self.get_related_concepts(c, depth=1, top_k=max_expand):
                expanded.add(neighbor)
        return list(expanded)

    # ==========================================================================
    # EBBINGHAUS UNUTMA EĞRİSİ + TIME-RANGED FTS5
    # ==========================================================================
    def _ebbinghaus_decay(
        self, memory_timestamp: float, now: Optional[float] = None
    ) -> float:
        """
        Ebbinghaus unutma eğrisi:  R(t) = exp(-t / S)

        - t: yaş (saat)
        - S: stabilite / yarı ömür (self.HALF_LIFE_HOURS)
        - 0.01 alt tabanı sayesinde eski anılar tamamen sıfırlanmaz,
          hâlâ sıralamada görünebilir.
        """
        if now is None:
            now = time.time()
        age_hours = max(0.0, (now - float(memory_timestamp)) / 3600.0)
        S = float(self.HALF_LIFE_HOURS)
        decay = math.exp(-age_hours / S)
        return max(0.01, decay)

    def recall(
        self,
        query: str,
        time_range: Optional[Tuple[float, float]] = None,
        limit: int = 5,
        use_concept_expansion: bool = True,
        apply_decay: bool = True,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        FTS5 + Ebbinghaus decay + konsept genişletmesi ile anı arar.

        Args:
            query: Arama metni.
            time_range: (start_ts, end_ts) tuple'ı. None ise tüm zaman.
            limit: Döndürülecek max sonuç.
            use_concept_expansion: Konsept ağı ile sorgu genişletme.
            apply_decay: Ebbinghaus decay uygulansın mı?
            category: Kategori filtresi.

        Returns:
            Skor ve meta veri içeren sözlük listesi.
        """
        if not query or not query.strip():
            return []

        fts_query = self._build_fts_query(query, use_concept_expansion)
        if not fts_query:
            return []

        with self._connect() as conn:
            where_clauses = ["episodic_memory_fts MATCH ?"]
            params: List[Any] = [fts_query]

            if time_range:
                start_ts, end_ts = time_range
                where_clauses.append("e.timestamp BETWEEN ? AND ?")
                params.extend([float(start_ts), float(end_ts)])

            if category:
                where_clauses.append("e.category = ?")
                params.append(category)

            sql = f"""
                SELECT
                    e.id, e.content, e.category, e.tags, e.mood,
                    e.importance, e.timestamp, e.access_count,
                    bm25(episodic_memory_fts) AS raw_bm25
                FROM episodic_memory_fts
                JOIN episodic_memory e ON e.id = episodic_memory_fts.rowid
                WHERE {' AND '.join(where_clauses)}
                ORDER BY raw_bm25
                LIMIT ?
            """
            params.append(max(limit * 3, limit))
            rows = conn.execute(sql, params).fetchall()

        now = time.time()
        scored: List[Dict[str, Any]] = []
        for r in rows:
            raw_bm25 = float(r["raw_bm25"])
            # BM25 negatif döner (düşük = iyi). Pozitif bir 'benzerlik'
            # skoruna çevir: 1 / (1 + |bm25|)
            base_similarity = 1.0 / (1.0 + abs(raw_bm25))

            if apply_decay:
                decay = self._ebbinghaus_decay(r["timestamp"], now)
            else:
                decay = 1.0

            importance_boost = 1.0 + (float(r["importance"]) * 0.5)
            access_boost = 1.0 + (min(int(r["access_count"]), 10) * 0.02)

            final = base_similarity * decay * importance_boost * access_boost

            scored.append(
                {
                    "id": r["id"],
                    "content": r["content"],
                    "category": r["category"],
                    "tags": json.loads(r["tags"]) if r["tags"] else [],
                    "mood": r["mood"],
                    "importance": float(r["importance"]),
                    "timestamp": float(r["timestamp"]),
                    "raw_bm25": raw_bm25,
                    "ebbinghaus_decay": round(decay, 4),
                    "base_similarity": round(base_similarity, 4),
                    "final_score": round(final, 4),
                }
            )

        scored.sort(key=lambda x: x["final_score"], reverse=True)
        scored = scored[:limit]

        if scored:
            self._bump_access([m["id"] for m in scored])
        return scored

    def _build_fts_query(self, query: str, use_expansion: bool = True) -> str:
        """FTS5 için güvenli ve (opsiyonel) zenginleştirilmiş sorgu üretir."""
        concepts = self._extract_concepts(query)
        if not concepts:
            concepts = [t for t in re.findall(r"\w+", query.lower()) if len(t) >= 2]
        if not concepts:
            return ""

        if use_expansion:
            expanded = self.expand_query(concepts, max_expand=3)
            tokens = list(set(concepts + expanded))
        else:
            tokens = list(set(concepts))

        # FTS5: prefix match + OR
        parts = [f'"{t}"*' for t in tokens if t]
        return " OR ".join(parts)

    def _bump_access(self, ids: Sequence[int]) -> None:
        """Erişim sayacı ve son erişim zaman damgasını günceller."""
        if not ids:
            return
        try:
            with self._connect() as conn:
                qmarks = ",".join("?" * len(ids))
                conn.execute(
                    f"UPDATE episodic_memory SET access_count = access_count + 1, "
                    f"last_access = ? WHERE id IN ({qmarks})",
                    [time.time()] + [int(i) for i in ids],
                )
                conn.commit()
        except sqlite3.Error as e:
            logger.error(f"_bump_access hatası: {e}")

    def _log_decay(self, memory_id: int, old_s: float, new_s: float) -> None:
        """Decay olayını gözlem tablosuna yazar (debug/analitik)."""
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO decay_log(memory_id, old_strength, new_strength, timestamp) "
                    "VALUES (?, ?, ?, ?)",
                    (memory_id, old_s, new_s, time.time()),
                )
                conn.commit()
        except sqlite3.Error:
            pass

    # ==========================================================================
    # PREDICTIVE PREFETCHING
    # ==========================================================================
    def prefetch(
        self,
        time_of_day: Optional[str] = None,
        category: Optional[str] = None,
        max_items: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Günün saatine ve kategoriye göre pasif önyükleme yapar.
        Henüz sık erişilmemiş ama yüksek önem skoruna sahip anıları
        working memory'ye taşır.
        """
        if time_of_day is None:
            hour = datetime.now().hour
            if 5 <= hour < 12:
                time_of_day = "sabah"
            elif 12 <= hour < 17:
                time_of_day = "öğlen"
            elif 17 <= hour < 22:
                time_of_day = "akşam"
            else:
                time_of_day = "gece"

        if time_of_day not in self.DEFAULT_TIME_OF_DAY_BUCKETS:
            time_of_day = "öğlen"

        time_to_mood = {
            "sabah": ["enerjik", "neutral", "task", "plan"],
            "öğlen": ["task", "urgent", "neutral", "work"],
            "akşam": ["rahat", "chitchat", "reflection", "summary"],
            "gece": ["reflection", "deep", "introspective", "dream"],
        }
        preferred_moods = time_to_mood.get(time_of_day, [])

        with self._connect() as conn:
            placeholders = ",".join("?" * len(preferred_moods)) or "''"
            sql = (
                f"SELECT * FROM episodic_memory "
                f"WHERE (importance >= 0.6 OR mood IN ({placeholders})) "
                f"AND access_count < 5 "
            )
            params: List[Any] = list(preferred_moods)

            if category:
                sql += "AND category = ? "
                params.append(category)

            sql += "ORDER BY importance DESC, timestamp DESC LIMIT ?"
            params.append(int(max_items))

            rows = conn.execute(sql, params).fetchall()

        loaded: List[Dict[str, Any]] = []
        for r in rows:
            memory = Memory(
                id=r["id"],
                content=r["content"],
                category=r["category"],
                tags=json.loads(r["tags"]) if r["tags"] else [],
                mood=r["mood"],
                timestamp=r["timestamp"],
                importance=r["importance"],
                session_id=r["session_id"],
                access_count=r["access_count"],
            )
            self._add_to_working(memory)
            loaded.append(memory.to_dict())

        logger.info(
            f"🔮 Predictive prefetch [{time_of_day}] -> {len(loaded)} anı yüklendi"
        )
        return loaded

    # ==========================================================================
    # HOLOGRAFİK CONTEXT BUILDER
    # ==========================================================================
    def build_context(
        self,
        query: str,
        time_range: Optional[Tuple[float, float]] = None,
        max_facts: int = 20,
        max_memories: int = 3,
        max_concepts: int = 8,
    ) -> ContextPayload:
        """
        LLM'e gönderilecek Holografik Context Payload'ı inşa eder.

        Birleştirir:
            1) Geçerli core_facts (Aktif)
            2) FTS5'ten en alakalı K (varsayılan 3) Episodic Memory
            3) İlişkili konseptler (Knowledge Graph)
            4) RAM'deki Working Memory snapshot
        """
        # 1) Aktif core facts
        active_facts = self.get_active_facts(limit=max_facts)
        facts_payload = [
            {
                "triple": [f["subject"], f["predicate"], f["object"]],
                "confidence": round(float(f["confidence"]), 3),
                "updated_at": f["updated_at"],
                "evidence_memory_id": f.get("evidence_memory_id"),
            }
            for f in active_facts
        ]

        # 2) Top-K episodic memory
        memories = self.recall(
            query,
            time_range=time_range,
            limit=max_memories,
            use_concept_expansion=True,
            apply_decay=True,
        )

        # 3) İlişkili konseptler (tohum = sorgudan çıkarılan konseptler)
        seeds = self._extract_concepts(query)[:5]
        related: List[Tuple[str, float]] = []
        for s in seeds:
            related.extend(self.get_related_concepts(s, depth=1, top_k=3))
        # Tekille ve sırala
        seen: set = set()
        related_unique: List[Dict[str, Any]] = []
        for concept, weight in sorted(related, key=lambda x: x[1], reverse=True):
            if concept in seen:
                continue
            seen.add(concept)
            related_unique.append({"concept": concept, "weight": round(weight, 3)})
            if len(related_unique) >= max_concepts:
                break

        # 4) Working memory snapshot
        working_snapshot = self.get_working_memory()

        payload = ContextPayload(
            query=query,
            generated_at=datetime.now().isoformat(timespec="seconds"),
            session={
                "session_id": self._current_session_id,
                "mood": self._current_mood,
            },
            core_facts=facts_payload,
            episodic_memories=memories,
            related_concepts=related_unique,
            working_memory=working_snapshot,
            stats={
                "total_active_facts": len(facts_payload),
                "retrieved_memories": len(memories),
                "related_concept_count": len(related_unique),
                "working_memory_size": len(working_snapshot),
                "working_memory_pressure": round(self._working_memory_pressure, 3),
                "half_life_hours": self.HALF_LIFE_HOURS,
            },
        )
        return payload

    # ==========================================================================
    # DREAM MODE (Asenkron Bakım)
    # ==========================================================================
    def _start_dream_mode(self) -> None:
        """Arka plan dream mode thread'ini başlatır."""
        with self._dream_lock:
            if self._dream_thread and self._dream_thread.is_alive():
                return
            self._dream_stop_event.clear()
            self._dream_thread = threading.Thread(
                target=self._dream_loop,
                name="MelekDreamMode",
                daemon=True,
            )
            self._dream_thread.start()
            logger.info("🌙 Dream mode thread başlatıldı (asenkron).")

    def stop_dream_mode(self) -> None:
        """Dream mode thread'ini güvenli şekilde durdurur."""
        self._dream_stop_event.set()
        if self._dream_thread:
            self._dream_thread.join(timeout=5)
            logger.info("🌙 Dream mode durduruldu.")

    def _dream_loop(self) -> None:
        """Periyodik olarak dream_cycle çalıştıran sonsuz döngü."""
        while not self._dream_stop_event.is_set():
            # Kesintiye duyarlı bekleme
            if self._dream_stop_event.wait(self.DREAM_INTERVAL_SEC):
                break
            try:
                self.dream_cycle()
            except Exception as e:
                logger.exception(f"Dream mode döngü hatası: {e}")

    def dream_cycle(self) -> Dict[str, int]:
        """
        Tek bir dream turu:
            1) Düşük ağırlıklı ve çok eski konsept kenarlarını budama
            2) Hiç erişilmemiş, önemsiz ve çok eski anıları yumuşak silme
            3) Decay log temizliği
            4) SQLite optimizasyonu (ANALYZE + VACUUM)
        """
        logger.info("💤 Dream cycle başladı...")
        stats = {
            "concepts_pruned": 0,
            "memories_pruned": 0,
            "decay_logs_pruned": 0,
        }

        with self._connect() as conn:
            # 1) Konsept budama (90 günden eski ve düşük ağırlık)
            cur = conn.execute(
                "DELETE FROM concept_graph "
                "WHERE weight < ? AND last_seen < ?",
                (self.CONCEPT_PRUNE_THRESHOLD, time.time() - 90 * 86400),
            )
            stats["concepts_pruned"] = cur.rowcount

            # 2) Anı budama (180 günden eski, erişilmemiş, düşük önem)
            cur = conn.execute(
                "DELETE FROM episodic_memory "
                "WHERE access_count = 0 AND importance < 0.3 "
                "AND timestamp < ?",
                (time.time() - 180 * 86400,),
            )
            stats["memories_pruned"] = cur.rowcount

            # 3) Decay log temizliği (30 günden eski)
            cur = conn.execute(
                "DELETE FROM decay_log WHERE timestamp < ?",
                (time.time() - 30 * 86400,),
            )
            stats["decay_logs_pruned"] = cur.rowcount

            conn.commit()

        # 4) SQLite optimizasyonu (VACUUM ayrı transaction gerektirir)
        try:
            with self._connect() as conn:
                conn.execute("ANALYZE")
                conn.commit()
            with self._connect() as conn:
                conn.execute("VACUUM")
        except sqlite3.OperationalError as e:
            logger.warning(f"VACUUM atlandı: {e}")

        self._cache_dirty = True
        logger.info(
            f"💤 Dream cycle tamamlandı: "
            f"{stats['concepts_pruned']} konsept, "
            f"{stats['memories_pruned']} anı, "
            f"{stats['decay_logs_pruned']} decay log temizlendi."
        )
        return stats

    async def async_dream_cycle(self) -> Dict[str, int]:
        """Asyncio uyumlu dream_cycle sarmalayıcısı."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.dream_cycle)

    # ==========================================================================
    # YARDIMCILAR
    # ==========================================================================
    @staticmethod
    def _normalize(text: str) -> str:
        """Metni normalleştir (küçük harf + trim)."""
        return (text or "").strip().lower()

    def get_statistics(self) -> Dict[str, Any]:
        """Bellek sisteminin özet istatistiklerini döner."""
        with self._connect() as conn:
            stats = {
                "episodic_count": conn.execute(
                    "SELECT COUNT(*) FROM episodic_memory"
                ).fetchone()[0],
                "active_facts": conn.execute(
                    "SELECT COUNT(*) FROM core_facts WHERE status='ACTIVE'"
                ).fetchone()[0],
                "deprecated_facts": conn.execute(
                    "SELECT COUNT(*) FROM core_facts WHERE status='DEPRECATED'"
                ).fetchone()[0],
                "changed_mind_facts": conn.execute(
                    "SELECT COUNT(*) FROM core_facts WHERE status='CHANGED_MIND'"
                ).fetchone()[0],
                "concept_edges": conn.execute(
                    "SELECT COUNT(*) FROM concept_graph"
                ).fetchone()[0],
                "sessions_count": conn.execute(
                    "SELECT COUNT(*) FROM sessions"
                ).fetchone()[0],
                "avg_importance": conn.execute(
                    "SELECT IFNULL(AVG(importance), 0) FROM episodic_memory"
                ).fetchone()[0],
            }
        stats["working_memory_size"] = len(self._working_memory)
        stats["working_memory_pressure"] = round(self._working_memory_pressure, 3)
        stats["current_session_id"] = self._current_session_id
        stats["current_mood"] = self._current_mood
        stats["half_life_hours"] = self.HALF_LIFE_HOURS
        stats["db_path"] = self.db_path
        return stats

    def close(self) -> None:
        """Tüm kaynakları serbest bırakır (dream mode + temizlik)."""
        try:
            self.stop_dream_mode()
        except Exception:
            pass
        self._working_memory.clear()
        logger.info("Melek Bilişsel Bellek kapatıldı.")


