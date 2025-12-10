"""
CHECK TRAINING DATA
===================
Displays how much training data you have collected.
"""

import os
from pathlib import Path

DATA_DIR = "training_data"
RANK_CLASSES = list("A23456789TJQK")
SUIT_CLASSES = ["c", "d", "h", "s"]
SUIT_NAMES = {"c": "clubs", "d": "diamonds", "h": "hearts", "s": "spades"}
MIN_RECOMMENDED = 10

def count_images(path):
    if not path.exists():
        return 0
    return len(list(path.glob("*.png")))

def main():
    print("="*60)
    print("TRAINING DATA STATUS")
    print("="*60)
    
    if not os.path.exists(DATA_DIR):
        print(f"\n❌ No training data found! Run collect_data.py first.")
        return
    
    # Check ranks
    print("\n📊 RANKS:")
    print("-"*40)
    rank_total = 0
    rank_missing = []
    rank_low = []
    
    for rank in RANK_CLASSES:
        path = Path(DATA_DIR) / "ranks" / rank
        count = count_images(path)
        rank_total += count
        
        if count == 0:
            status = "❌ MISSING"
            rank_missing.append(rank)
        elif count < MIN_RECOMMENDED:
            status = f"⚠️  LOW ({count})"
            rank_low.append(rank)
        else:
            status = f"✅ OK ({count})"
        
        rank_name = "10" if rank == "T" else rank
        print(f"  {rank_name:>2}: {status}")
    
    # Check suits
    print("\n📊 SUITS:")
    print("-"*40)
    suit_total = 0
    suit_missing = []
    suit_low = []
    
    for suit in SUIT_CLASSES:
        path = Path(DATA_DIR) / "suits" / suit
        count = count_images(path)
        suit_total += count
        
        if count == 0:
            status = "❌ MISSING"
            suit_missing.append(suit)
        elif count < MIN_RECOMMENDED:
            status = f"⚠️  LOW ({count})"
            suit_low.append(suit)
        else:
            status = f"✅ OK ({count})"
        
        print(f"  {SUIT_NAMES[suit]:>8}: {status}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"\nTotal rank images: {rank_total}")
    print(f"Total suit images: {suit_total}")
    
    ready = True
    
    if rank_missing:
        print(f"\n❌ Missing rank data: {', '.join(rank_missing)}")
        ready = False
    if suit_missing:
        print(f"❌ Missing suit data: {', '.join(SUIT_NAMES[s] for s in suit_missing)}")
        ready = False
    if rank_low:
        print(f"\n⚠️  Low rank data (<{MIN_RECOMMENDED}): {', '.join(rank_low)}")
    if suit_low:
        print(f"⚠️  Low suit data (<{MIN_RECOMMENDED}): {', '.join(SUIT_NAMES[s] for s in suit_low)}")
    
    if ready and not rank_low and not suit_low:
        print("\n✅ READY TO TRAIN! Run: python train_model.py")
    elif ready:
        print("\n⚠️  Can train but more data recommended. Run: python train_model.py")
        print("   Or collect more: python collect_data.py")
    else:
        print("\n❌ NOT READY - Collect more data: python collect_data.py")

if __name__ == "__main__":
    main()

