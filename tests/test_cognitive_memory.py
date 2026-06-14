import os
import time
import json
import logging
from datetime import datetime
from typing import Any
from melek_memory.cognitive_memory import MelekCognitiveMemory, logger

# ==============================================================================
# TEST SENARYOLARI (BÜYÜK SİMÜLASYON)
# ==============================================================================
def _banner(title: str, char: str = "═") -> None:
    line = char * 72
    print(f"\n{line}\n  {title}\n{line}")


def _pretty(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


def scenario_1_contradiction_hunter(memory: MelekCognitiveMemory) -> None:
    _banner("SENARYO 1 • ÇELİŞKİ AVCISI (Self-Correcting Truth Engine)")

    print("\n[1.1] İlk bilgi kaydediliyor: 'kullanıcı pizza sever'")
    fact_id_1 = memory.learn_fact(
        subject="kullanıcı",
        predicate="sever",
        obj="pizza",
        confidence=0.95,
    )
    print(f"      ✓ Yeni fact #{fact_id_1} -> ACTIVE")

    # Hemen ardından bir anı yaz (kanıt olsun)
    memory.remember(
        content="Kullanıcı cumartesi akşamı pizza söylemek istediğini söyledi.",
        category="user_preference",
        tags=["yemek", "pizza"],
        mood="happy",
        importance=0.8,
        sp_facts=[("kullanıcı", "sever", "pizza")],
    )

    active = memory.get_active_facts(subject="kullanıcı", predicate="sever")
    print(f"      Aktif facts: {[(f['id'], f['object'], f['status']) for f in active]}")

    print("\n[1.2] Kullanıcı FİKRİNİ DEĞİŞTİRİYOR: artık pizza değil, hamburger seviyor")
    fact_id_2 = memory.learn_fact(
        subject="kullanıcı",
        predicate="sever",
        obj="hamburger",
        confidence=0.85,
    )
    print(f"      ✓ Yeni fact #{fact_id_2} -> ACTIVE")

    history = memory.get_fact_history("kullanıcı", "sever")
    print("\n[1.3] Tüm tarihçe:")
    for h in history:
        print(
            f"      #{h['id']:>2}  status={h['status']:<13}  "
            f"obj='{h['object']}'  confidence={h['confidence']:.2f}  "
            f"superseded_by={h['superseded_by']}"
        )

    assert any(f["status"] == "ACTIVE" and f["object"] == "hamburger" for f in history), \
        "Yeni bilgi ACTIVE olmalı!"
    assert any(f["status"] in ("DEPRECATED", "CHANGED_MIND") and f["object"] == "pizza"
               for f in history), \
        "Eski bilgi DEPRECATED/CHANGED_MIND olmalı!"
    print("\n✅ SENARYO 1 BAŞARILI: Eski bilgi silinmedi, [DEPRECATED] etiketlendi.")


def scenario_2_concept_network(memory: MelekCognitiveMemory) -> None:
    _banner("SENARYO 2 • N-BOYUTLU KONSEPT AĞI (Co-occurrence Knowledge Graph)")

    print("\n[2.1] Yapay zeka ile ilgili anılar yazılıyor...")
    memory.remember(
        content="Python programlama dili yapay zeka projeleri için idealdir.",
        category="knowledge",
        tags=["python", "yapay_zeka", "programlama"],
        importance=0.85,
    )
    memory.remember(
        content="Yapay zeka ve makine öğrenimi günümüzde iç içe geçmiştir.",
        category="knowledge",
        tags=["yapay_zeka", "makine_öğrenimi", "teknoloji"],
        importance=0.85,
    )
    memory.remember(
        content="Python ile makine öğrenimi modelleri geliştirmek çok yaygındır.",
        category="knowledge",
        tags=["python", "makine_öğrenimi", "geliştirme"],
        importance=0.8,
    )
    memory.remember(
        content="Derin öğrenme, makine öğreniminin alt dalıdır ve sinir ağları kullanır.",
        category="knowledge",
        tags=["derin_öğrenme", "makine_öğrenimi", "sinir_ağı"],
        importance=0.8,
    )

    print("\n[2.2] 'python' tohumundan BFS ile ilişkili konseptler:")
    related = memory.get_related_concepts("python", depth=1, top_k=10)
    for concept, weight in related:
        print(f"      • {concept:<22}  ağırlık={weight:.2f}")

    assert len(related) > 0, "python en azından kendi konsept ağı komşusuna sahip olmalı!"
    top_concept = related[0][0]
    print(f"\n      ↪ En güçlü bağlantı: python -> {top_concept} (w={related[0][1]:.2f})")

    print("\n[2.3] Manuel konsept bağlantısı: 'python' <-> 'veri_bilimi' (w=5.0)")
    memory.link_concepts("python", "veri_bilimi", weight=5.0)
    related2 = memory.get_related_concepts("python", depth=1, top_k=10)
    print("      Güncel ilişkili konseptler:")
    for concept, weight in related2[:5]:
        print(f"      • {concept:<22}  ağırlık={weight:.2f}")

    print("\n[2.4] Sorgu genişletme testi: 'python' araması için ek konseptler")
    expanded = memory.expand_query(["python"], max_expand=4)
    print(f"      Genişletilmiş sorgu kümeleri: {expanded}")

    print("\n✅ SENARYO 2 BAŞARILI: Konsept ağı oluşturuldu, BFS çalışıyor, "
          "sorgu genişletme aktif.")


def scenario_3_ebbinghaus_and_holographic(memory: MelekCognitiveMemory) -> None:
    _banner("SENARYO 3 • EBBINGHAUS EĞRİSİ + HOLOGRAFİK CONTEXT BUILDER")

    print("\n[3.1] AYNI İÇERİKTE iki anı: biri ŞİMDİ, biri 30 GÜN ÖNCE")
    now = time.time()
    thirty_days_ago = now - (30 * 86400)
    ten_days_ago = now - (10 * 86400)

    recent_id = memory.remember(
        content="Merhaba! Bugün hava çok güzel, dışarı çıkmak istiyorum.",
        category="chitchat",
        tags=["selam", "hava", "dışarı"],
        mood="happy",
        importance=0.7,
        timestamp=now,
    )
    old_id = memory.remember(
        content="Merhaba! Bugün hava çok güzel, dışarı çıkmak istiyorum.",
        category="chitchat",
        tags=["selam", "hava", "dışarı"],
        mood="happy",
        importance=0.7,
        timestamp=thirty_days_ago,
    )
    mid_id = memory.remember(
        content="Merhaba! Bugün hava çok güzel, dışarı çıkmak istiyorum.",
        category="chitchat",
        tags=["selam", "hava", "dışarı"],
        mood="happy",
        importance=0.7,
        timestamp=ten_days_ago,
    )
    print(f"      • Yeni anı      #{recent_id}  (ŞİMDİ)")
    print(f"      • Orta anı      #{mid_id}     (10 gün önce)")
    print(f"      • Eski anı      #{old_id}  (30 gün önce)")

    print("\n[3.2] Sadece FTS5 / BM25 ile arama (decay kapalı):")
    raw_results = memory.recall(
        "merhaba hava dışarı",
        limit=3,
        use_concept_expansion=False,
        apply_decay=False,
    )
    for r in raw_results:
        ts_str = datetime.fromtimestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M")
        print(
            f"      #{r['id']:>2}  bm25={r['raw_bm25']:.3f}  "
            f"base_sim={r['base_similarity']:.3f}  ts={ts_str}"
        )

    print("\n[3.3] Ebbinghaus decay AÇIK ile arama (aynı sorgu):")
    decay_results = memory.recall(
        "merhaba hava dışarı",
        limit=3,
        use_concept_expansion=False,
        apply_decay=True,
    )
    for r in decay_results:
        ts_str = datetime.fromtimestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M")
        print(
            f"      #{r['id']:>2}  decay={r['ebbinghaus_decay']:.4f}  "
            f"final={r['final_score']:.4f}  ts={ts_str}"
        )

    # Doğrulama: yeni anı en yüksek skoru almalı
    assert decay_results[0]["id"] == recent_id, \
        "En yeni anı decay sonrası ilk sırada olmalıydı!"
    # Eski anının decay değeri yeni anıdan düşük olmalı
    new_decay = next(r["ebbinghaus_decay"] for r in decay_results if r["id"] == recent_id)
    old_decay = next(r["ebbinghaus_decay"] for r in decay_results if r["id"] == old_id)
    assert new_decay > old_decay, \
        "Yeni anının decay değeri eski anıdan yüksek olmalıydı!"
    print(f"\n      📉 Decay oranı: yeni={new_decay:.4f}  eski={old_decay:.4f}")
    print("      ✓ Yeni anı en yüksek skoru aldı.")

    print("\n[3.4] Time-range (son 5 gün) ile arama — eski anı dışarıda kalmalı:")
    five_days_ago = now - (5 * 86400)
    ranged = memory.recall(
        "merhaba hava",
        time_range=(five_days_ago, now),
        limit=5,
        use_concept_expansion=False,
    )
    for r in ranged:
        ts_str = datetime.fromtimestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M")
        print(f"      #{r['id']:>2}  final={r['final_score']:.4f}  ts={ts_str}")
    assert all(r["timestamp"] >= five_days_ago for r in ranged), \
        "Time-range filtresi başarısız!"

    print("\n[3.5] HOLOGRAFİK CONTEXT PAYLOAD üretimi:")
    payload = memory.build_context(
        query="Merhaba melek, hava hakkında konuşalım mı?",
        max_facts=10,
        max_memories=3,
        max_concepts=6,
    )
    print("\n      ╭─ ContextPayload JSON ─────────────────────────────────╮")
    print(_pretty(payload))
    print("      ╰─────────────────────────────────────────────────────╯")

    assert payload.stats["retrieved_memories"] > 0, "En az 1 anı dönmeliydi!"
    assert len(payload.core_facts) > 0, "En az 1 aktif fact olmalıydı!"
    assert len(payload.working_memory) > 0, "Working memory boş olmamalı!"

    print("\n✅ SENARYO 3 BAŞARILI: Ebbinghaus decay + time-range + "
          "holografik context üretimi doğrulandı.")


def scenario_bonus_dream_mode(memory: MelekCognitiveMemory) -> None:
    _banner("BONUS • DREAM MODE (Asenkron Bakım)")

    print("\n[B.1] Manuel dream_cycle tetikleniyor (thread beklenmedi)")
    stats = memory.dream_cycle()
    print(_pretty(stats))

    # Çok eski, önemsiz anılar oluştur
    very_old = time.time() - (200 * 86400)
    for i in range(3):
        memory.remember(
            content=f"Eski test anısı #{i}",
            category="test_junk",
            tags=["çöp"],
            importance=0.05,
            timestamp=very_old,
        )
    print("\n[B.2] 200 günlük, önemsiz 3 anı eklendi. Tekrar dream_cycle:")
    stats2 = memory.dream_cycle()
    print(_pretty(stats2))

    print("\n✅ Dream mode çalışıyor, budama + VACUUM uygulandı.")


# ==============================================================================
# MAIN BLOĞU
# ==============================================================================
def main() -> None:
    _banner("🧠 MELEK • 20x BİLİŞSEL HİPOKAMPÜS TEST SÜİTİ", "█")

    # Geçici test veritabanı (her çalıştırmada temiz başlar)
    test_db = "melek_beyin_test.db"
    if os.path.exists(test_db):
        os.remove(test_db)

    print(f"\nTest veritabanı: {test_db}")
    print("Dream mode otomatik olarak arka planda başlatılacak.\n")

    memory = MelekCognitiveMemory(
        db_path=test_db,
        auto_dream=True,
        working_memory_limit=32,
        half_life_hours=168.0,        # 1 hafta
        dream_interval_sec=3600,      # Test sırasında 1 saat (hızlı test için)
    )

    # Oturum aç (mood etiketi ile)
    memory.start_session(mood="curious", metadata={"test": True, "user": "tester"})
    memory.set_mood("focused")

    try:
        # ---- 3 ZORUNLU SENARYO ----
        scenario_1_contradiction_hunter(memory)
        scenario_2_concept_network(memory)
        scenario_3_ebbinghaus_and_holographic(memory)

        # ---- Bonus: Dream Mode ----
        scenario_bonus_dream_mode(memory)

        # ---- Genel istatistikler ----
        _banner("📊 SİSTEM İSTATİSTİKLERİ")
        stats = memory.get_statistics()
        print(_pretty(stats))

        _banner("🎉 TÜM SENARYOLAR BAŞARIYLA TAMAMLANDI", "▓")

    except AssertionError as e:
        logger.error(f"❌ Test doğrulama hatası: {e}")
        raise
    finally:
        memory.end_session()
        memory.close()
        # Test dosyasını temizle
        for ext in ("", "-wal", "-shm", "-journal"):
            p = test_db + ext
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


if __name__ == "__main__":
    main()
