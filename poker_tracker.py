"""
POKER TABLE TRACKER - Interactive Version
==========================================
Click buttons to track player actions.
OCR reads bet amounts (310K, 2M, 1B, 5.5M format).
"""

import cv2
import numpy as np
import mss
import keyboard
import json
import os
import re
import tkinter as tk
from tkinter import ttk
from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum
import threading
import pytesseract

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from treys import Card, Evaluator, Deck

# Try to find Tesseract
for path in [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"C:\Users\ggore\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
]:
    if os.path.exists(path):
        pytesseract.pytesseract.tesseract_cmd = path
        break

# ============ CONSTANTS ============

CONFIG_FILE = "poker_tracker_config.json"
RANK_CLASSES = list("A23456789TJQK")
SUIT_CLASSES = ["c", "d", "h", "s"]
IMG_SIZE_RANK = (64, 80)
IMG_SIZE_SUIT = (64, 64)


class Action(Enum):
    WAITING = "Waiting"
    FOLD = "FOLD"
    CHECK = "CHECK"
    CALL = "CALL"
    BET = "BET"
    RAISE = "RAISE"
    ALL_IN = "ALL-IN"


class Position(Enum):
    BTN = "BTN"
    SB = "SB"
    BB = "BB"
    UTG = "UTG"
    UTG1 = "UTG+1"
    UTG2 = "UTG+2"
    MP = "MP"
    MP1 = "MP+1"
    CO = "CO"


class Round(Enum):
    PREFLOP = "Pre-Flop"
    FLOP = "Flop"
    TURN = "Turn"
    RIVER = "River"


@dataclass
class PlayerStats:
    """Long-term statistics for a player (persists across hands)."""
    hands_played: int = 0
    vpip_count: int = 0  # Voluntarily Put $ In Pot (not just BB)
    pfr_count: int = 0   # Pre-Flop Raise
    three_bet_opportunities: int = 0
    three_bet_count: int = 0
    cbet_opportunities: int = 0
    cbet_count: int = 0
    fold_to_cbet_opportunities: int = 0
    fold_to_cbet_count: int = 0
    wtsd_opportunities: int = 0  # Went To ShowDown
    wtsd_count: int = 0
    aggression_bets: int = 0
    aggression_calls: int = 0
    
    @property
    def vpip(self) -> float:
        return (self.vpip_count / self.hands_played * 100) if self.hands_played > 0 else 0
    
    @property
    def pfr(self) -> float:
        return (self.pfr_count / self.hands_played * 100) if self.hands_played > 0 else 0
    
    @property
    def three_bet(self) -> float:
        return (self.three_bet_count / self.three_bet_opportunities * 100) if self.three_bet_opportunities > 0 else 0
    
    @property
    def cbet(self) -> float:
        return (self.cbet_count / self.cbet_opportunities * 100) if self.cbet_opportunities > 0 else 0
    
    @property
    def aggression_factor(self) -> float:
        return (self.aggression_bets / self.aggression_calls) if self.aggression_calls > 0 else 0


@dataclass
class RoundAction:
    """Single action taken in a round."""
    action: Action
    bet_amount: str = ""
    facing_raise: bool = False
    

@dataclass
class Player:
    seat: int
    position: Optional[Position] = None
    is_active: bool = True
    current_action: Action = Action.WAITING
    bet_amount: str = ""
    is_hero: bool = False
    is_empty: bool = False
    
    # Action history for current hand (per round)
    preflop_actions: List[RoundAction] = field(default_factory=list)
    flop_actions: List[RoundAction] = field(default_factory=list)
    turn_actions: List[RoundAction] = field(default_factory=list)
    river_actions: List[RoundAction] = field(default_factory=list)
    
    # Long-term stats
    stats: PlayerStats = field(default_factory=PlayerStats)
    
    # Estimated range (list of hand combos like "AA", "AKs", etc.)
    estimated_range: List[str] = field(default_factory=list)
    range_strength: float = 1.0  # 0-1, how strong their range is
    
    def get_actions_for_round(self, round: Round) -> List[RoundAction]:
        if round == Round.PREFLOP:
            return self.preflop_actions
        elif round == Round.FLOP:
            return self.flop_actions
        elif round == Round.TURN:
            return self.turn_actions
        else:
            return self.river_actions
    
    def add_action(self, round: Round, action: Action, bet: str = "", facing_raise: bool = False):
        ra = RoundAction(action=action, bet_amount=bet, facing_raise=facing_raise)
        if round == Round.PREFLOP:
            self.preflop_actions.append(ra)
        elif round == Round.FLOP:
            self.flop_actions.append(ra)
        elif round == Round.TURN:
            self.turn_actions.append(ra)
        else:
            self.river_actions.append(ra)
    
    def reset_for_new_hand(self):
        self.is_active = True
        self.current_action = Action.WAITING
        self.bet_amount = ""
        self.preflop_actions = []
        self.flop_actions = []
        self.turn_actions = []
        self.river_actions = []
        self.estimated_range = []
        self.range_strength = 1.0
    
    def reset_for_new_round(self):
        """Reset action for new betting round (but keep history)."""
        self.current_action = Action.WAITING
        self.bet_amount = ""


@dataclass 
class HandHistory:
    """Complete record of a hand."""
    hand_number: int = 0
    hero_cards: List[str] = field(default_factory=list)
    board_cards: List[str] = field(default_factory=list)
    button_seat: int = 0
    pot_size: str = "0"
    winner: Optional[int] = None  # seat number
    # Per-player action log
    player_actions: dict = field(default_factory=dict)  # {seat: {round: [actions]}}


@dataclass 
class GameState:
    round: Round = Round.PREFLOP
    previous_round: Round = Round.PREFLOP  # Track round changes
    hero_cards: List[str] = field(default_factory=list)
    board_cards: List[str] = field(default_factory=list)
    players: List[Player] = field(default_factory=list)
    pot_amount: str = "0"
    button_seat: int = 0
    
    # Hand tracking
    hand_number: int = 0
    hand_history: List[HandHistory] = field(default_factory=list)
    current_hand: Optional[HandHistory] = None
    
    # Track if there's been a raise this round
    raise_count_this_round: int = 0
    last_raiser_seat: Optional[int] = None
    
    def on_round_change(self, new_round: Round):
        """Called when round changes - reset player actions for new round."""
        if new_round != self.previous_round:
            print(f"Round changed: {self.previous_round.value} → {new_round.value}")
            self.previous_round = self.round
            self.round = new_round
            self.raise_count_this_round = 0
            self.last_raiser_seat = None
            
            # Reset current actions but keep history
            for p in self.players:
                if not p.is_empty:
                    p.reset_for_new_round()
    
    def record_action(self, seat: int, action: Action, bet: str = ""):
        """Record an action and update stats."""
        player = self.players[seat]
        facing_raise = self.raise_count_this_round > 0
        
        # Add to history
        player.add_action(self.round, action, bet, facing_raise)
        
        # Update stats
        if self.round == Round.PREFLOP and not player.is_hero:
            if action in [Action.CALL, Action.RAISE, Action.ALL_IN]:
                player.stats.vpip_count += 1
            if action in [Action.RAISE, Action.ALL_IN]:
                player.stats.pfr_count += 1
                if facing_raise:
                    player.stats.three_bet_count += 1
            if facing_raise:
                player.stats.three_bet_opportunities += 1
        
        # Track aggression
        if action in [Action.BET, Action.RAISE, Action.ALL_IN]:
            player.stats.aggression_bets += 1
            self.raise_count_this_round += 1
            self.last_raiser_seat = seat
        elif action == Action.CALL:
            player.stats.aggression_calls += 1
        
        # Update range estimation
        self.update_player_range(seat, action, facing_raise)
    
    def update_player_range(self, seat: int, action: Action, facing_raise: bool):
        """Narrow player's estimated range based on action."""
        player = self.players[seat]
        
        # Simple range estimation based on action
        if self.round == Round.PREFLOP:
            if action == Action.RAISE and not facing_raise:
                # Open raise - typically top 15-25% of hands
                player.range_strength = min(player.range_strength, 0.25)
            elif action == Action.RAISE and facing_raise:
                # 3-bet - typically top 5-10%
                player.range_strength = min(player.range_strength, 0.10)
            elif action == Action.CALL and facing_raise:
                # Cold call - typically 10-20%
                player.range_strength = min(player.range_strength, 0.20)
            elif action == Action.CALL:
                # Limp - wide range but capped
                player.range_strength = min(player.range_strength, 0.40)
        else:
            # Postflop adjustments
            if action in [Action.BET, Action.RAISE]:
                # Aggression = stronger range
                player.range_strength *= 0.7
            elif action == Action.CALL:
                # Calling = drawing or medium strength
                player.range_strength *= 0.9
    
    def reset_for_new_hand(self):
        """Complete reset for new hand."""
        # Save current hand to history
        if self.current_hand:
            self.hand_history.append(self.current_hand)
        
        self.hand_number += 1
        self.round = Round.PREFLOP
        self.previous_round = Round.PREFLOP
        self.hero_cards = []
        self.board_cards = []
        self.pot_amount = "0"
        self.raise_count_this_round = 0
        self.last_raiser_seat = None
        
        # Move button clockwise
        old_btn = self.button_seat
        while True:
            self.button_seat = (self.button_seat + 1) % 9
            if not self.players[self.button_seat].is_empty:
                break
            if self.button_seat == old_btn:
                break
        
        # Reset players
        for p in self.players:
            if not p.is_empty:
                p.stats.hands_played += 1
            p.reset_for_new_hand()
        
        # Start new hand record
        self.current_hand = HandHistory(
            hand_number=self.hand_number,
            button_seat=self.button_seat
        )
    
    def assign_positions(self):
        """Assign positions to active (non-empty) players only."""
        position_order = [
            Position.BTN, Position.SB, Position.BB,
            Position.UTG, Position.UTG1, Position.UTG2,
            Position.MP, Position.MP1, Position.CO
        ]
        
        # Get list of active (non-empty) seat indices, starting from button
        active_seats = []
        for i in range(9):
            seat_idx = (self.button_seat + i) % 9
            if not self.players[seat_idx].is_empty:
                active_seats.append(seat_idx)
        
        # Assign positions to active players only
        for pos_idx, seat_idx in enumerate(active_seats):
            if pos_idx < len(position_order):
                self.players[seat_idx].position = position_order[pos_idx]
            else:
                self.players[seat_idx].position = None
        
        # Clear positions for empty seats
        for player in self.players:
            if player.is_empty:
                player.position = None


# ============ STRATEGY ADVISOR ============

# Preflop hand rankings (1 = best, higher = worse)
# Based on Sklansky-Chubukov rankings
PREFLOP_RANKINGS = {
    # Premium (Tier 1) - Always raise
    "AA": 1, "KK": 2, "QQ": 3, "JJ": 4, "AKs": 5, "AKo": 6,
    # Strong (Tier 2) - Raise, call 3-bet
    "TT": 7, "AQs": 8, "AQo": 9, "AJs": 10, "KQs": 11,
    "99": 12, "ATs": 13, "KJs": 14, "QJs": 15, "JTs": 16,
    # Playable (Tier 3) - Raise in position, call raises
    "88": 17, "KQo": 18, "A9s": 19, "A8s": 20, "KTs": 21,
    "QTs": 22, "T9s": 23, "98s": 24, "77": 25, "AJo": 26,
    # Speculative (Tier 4) - Play in position, fold to raises
    "66": 27, "55": 28, "A7s": 29, "A6s": 30, "A5s": 31, "A4s": 32, "A3s": 33, "A2s": 34,
    "K9s": 35, "Q9s": 36, "J9s": 37, "87s": 38, "76s": 39, "65s": 40,
    "44": 41, "33": 42, "22": 43, "KJo": 44, "QJo": 45, "JTo": 46,
    # Marginal (Tier 5) - Only in late position, fold to any action
    "ATo": 47, "K8s": 48, "K7s": 49, "K6s": 50, "K5s": 51, "K4s": 52, "K3s": 53, "K2s": 54,
    "Q8s": 55, "J8s": 56, "T8s": 57, "97s": 58, "86s": 59, "75s": 60, "64s": 61, "54s": 62,
    "T9o": 63, "98o": 64, "87o": 65,
}

EVALUATOR = Evaluator()

def get_preflop_hand_key(cards):
    """Convert two cards to preflop hand key like 'AKs' or 'AKo'."""
    if len(cards) != 2:
        return None
    
    try:
        # Parse cards (format like "Ah", "Ks")
        r1, s1 = cards[0][0], cards[0][1]
        r2, s2 = cards[1][0], cards[1][1]
        
        # Sort ranks (A > K > Q > J > T > 9...)
        rank_order = "AKQJT98765432"
        if rank_order.index(r1) > rank_order.index(r2):
            r1, s1, r2, s2 = r2, s2, r1, s1
        
        # Pair
        if r1 == r2:
            return f"{r1}{r2}"
        
        # Suited or offsuit
        suited = "s" if s1 == s2 else "o"
        return f"{r1}{r2}{suited}"
    except:
        return None


def get_hand_tier(hand_key):
    """Get tier (1-5) for preflop hand. 0 = fold."""
    if not hand_key:
        return 0
    rank = PREFLOP_RANKINGS.get(hand_key, 100)
    if rank <= 6:
        return 1  # Premium
    elif rank <= 16:
        return 2  # Strong
    elif rank <= 26:
        return 3  # Playable
    elif rank <= 46:
        return 4  # Speculative
    elif rank <= 65:
        return 5  # Marginal
    return 0  # Trash


def card_str_to_treys(card_str):
    """Convert 'Ah' to treys Card format."""
    try:
        rank = card_str[0]
        suit = card_str[1]
        return Card.new(f"{rank}{suit}")
    except:
        return None


def evaluate_hand_strength(hero_cards, board_cards):
    """Evaluate current hand strength (0-1 scale, 1=best)."""
    try:
        # Convert cards
        hero = [card_str_to_treys(c) for c in hero_cards if c and c != "--" and c != "??"]
        board = [card_str_to_treys(c) for c in board_cards if c and c != "--" and c != "??"]
        
        if len(hero) != 2:
            return 0.5
        
        hero = [c for c in hero if c is not None]
        board = [c for c in board if c is not None]
        
        if len(hero) != 2:
            return 0.5
        
        if len(board) < 3:
            # Preflop - use hand rankings
            hand_key = get_preflop_hand_key(hero_cards)
            tier = get_hand_tier(hand_key)
            return max(0.1, 1.0 - (tier * 0.15))
        
        # Postflop - use treys evaluator
        score = EVALUATOR.evaluate(board, hero)
        # Score is 1 (royal flush) to 7462 (worst). Convert to 0-1.
        strength = 1.0 - (score / 7462.0)
        return strength
    except Exception as e:
        print(f"Hand eval error: {e}")
        return 0.5


def calculate_equity_simple(hero_cards, board_cards, num_opponents=1):
    """Simple equity estimation based on hand strength."""
    strength = evaluate_hand_strength(hero_cards, board_cards)
    # Adjust for number of opponents
    equity = strength ** (0.7 + 0.1 * num_opponents)
    return equity


def get_strategy_advice(state):
    """
    Analyze the current game state and suggest the best action.
    Returns (action, reasoning)
    """
    hero_cards = state.hero_cards
    board_cards = state.board_cards
    hero_position = state.players[0].position
    current_round = state.round
    
    # Count active players and their actions
    active_players = [p for p in state.players[1:] if p.is_active and not p.is_empty]
    num_opponents = len(active_players)
    
    raisers = [p for p in active_players if p.current_action == Action.RAISE]
    checkers = [p for p in active_players if p.current_action == Action.CHECK]
    folders = [p for p in state.players[1:] if p.current_action == Action.FOLD]
    
    facing_raise = len(raisers) > 0
    num_raises = len(raisers)
    
    # Parse pot amount
    try:
        pot_str = state.pot_amount.upper().replace(",", "")
        if "K" in pot_str:
            pot = float(pot_str.replace("K", "")) * 1000
        elif "M" in pot_str:
            pot = float(pot_str.replace("M", "")) * 1000000
        elif "B" in pot_str:
            pot = float(pot_str.replace("B", "")) * 1000000000
        else:
            pot = float(pot_str) if pot_str else 0
    except:
        pot = 0
    
    # Get hand info
    hand_key = get_preflop_hand_key(hero_cards)
    tier = get_hand_tier(hand_key)
    strength = evaluate_hand_strength(hero_cards, board_cards)
    
    # Position multiplier (later = better)
    position_names = ["BTN", "CO", "MP1", "MP", "UTG2", "UTG1", "UTG", "BB", "SB"]
    late_positions = [Position.BTN, Position.CO, Position.MP1]
    is_late = hero_position in late_positions if hero_position else False
    is_blind = hero_position in [Position.SB, Position.BB] if hero_position else False
    
    reasons = []
    
    # ============ PREFLOP ============
    if current_round == Round.PREFLOP:
        reasons.append(f"Hand: {hand_key or '??'} (Tier {tier})")
        reasons.append(f"Position: {hero_position.value if hero_position else '??'}")
        
        # Special case: BB with no raise = free check option
        is_bb = hero_position == Position.BB
        is_sb = hero_position == Position.SB
        
        # Sizing guide (based on standard GTO sizing):
        # Open raise: 2.2-3x BB (smaller in late position, larger early)
        # 3-bet IP: 3x the open | 3-bet OOP: 3.5-4x the open
        # 4-bet: 2.2-2.5x the 3-bet
        
        if facing_raise:
            reasons.append(f"Facing {num_raises} raise(s)")
            
            # Facing raise - need strong hand
            if tier == 1:
                # 3-bet sizing: 3x IP, 4x OOP
                sizing = "3x their raise" if is_late else "3.5-4x their raise"
                return f"RAISE ({sizing})", reasons + [
                    "Premium hand - 3-bet for value",
                    "Sizing: 3x in position, 3.5-4x out of position"
                ]
            elif tier == 2:
                if num_raises == 1:
                    return "CALL", reasons + ["Strong hand - call single raise, set mine / see flop"]
                else:
                    return "FOLD", reasons + ["Multiple raises = likely AA/KK - need premium to continue"]
            elif tier == 3:
                if is_late and num_raises == 1:
                    return "CALL", reasons + ["Position + playable hand = profitable call"]
                elif is_bb and num_raises == 1:
                    return "CALL", reasons + ["BB defense - already invested, good pot odds"]
                else:
                    return "FOLD", reasons + ["Out of position vs raise - negative EV"]
            elif tier == 4 and is_bb and num_raises == 1:
                return "CALL", reasons + ["BB getting ~3:1 pot odds, speculative hand can hit"]
            else:
                return "FOLD", reasons + ["Hand too weak vs aggression - save chips"]
        else:
            # No raise yet - OPEN RAISE or check/fold
            # Open raise sizing: 2.2x (BTN), 2.5x (CO/MP), 3x (EP)
            if is_bb:
                # BB with no raise = CHECK (free flop!)
                if tier == 1:
                    return "RAISE (3-4x BB)", reasons + [
                        "Premium in BB - raise for value vs limpers",
                        "Sizing: 3x + 1BB per limper"
                    ]
                elif tier == 2:
                    return "RAISE (3x BB)", reasons + [
                        "Strong hand - raise to build pot",
                        "Sizing: 3x BB to punish limpers"
                    ]
                else:
                    return "CHECK", reasons + [
                        "Free flop in BB - never fold when you can check!",
                        "See flop with any hand, evaluate postflop"
                    ]
            elif is_sb:
                # SB - need to complete or raise
                if tier == 1:
                    return "RAISE (3x BB)", reasons + [
                        "Premium in SB - raise for value",
                        "Sizing: 3x BB standard"
                    ]
                elif tier == 2:
                    return "RAISE (3x BB)", reasons + [
                        "Strong hand - raise, don't limp",
                        "Limping SB is usually -EV"
                    ]
                elif tier <= 4:
                    return "CALL (complete)", reasons + [
                        "Complete SB with playable hand",
                        "Only 0.5BB more to see flop"
                    ]
                else:
                    return "FOLD", reasons + [
                        "Weak hand - don't complete SB",
                        "0.5BB saved adds up over time"
                    ]
            else:
                # Other positions - OPEN RAISE or FOLD
                # Sizing varies by position
                if hero_position in [Position.UTG, Position.UTG1, Position.UTG2]:
                    open_size = "3x BB"
                    size_reason = "Larger sizing from EP (fewer callers)"
                elif hero_position in [Position.MP, Position.MP1]:
                    open_size = "2.5x BB"
                    size_reason = "Standard MP open sizing"
                else:  # CO, BTN
                    open_size = "2.2-2.5x BB"
                    size_reason = "Smaller sizing in LP (more steals)"
                
                if tier == 1:
                    return f"RAISE ({open_size})", reasons + [
                        "Premium hand - always raise",
                        size_reason
                    ]
                elif tier == 2:
                    return f"RAISE ({open_size})", reasons + [
                        "Strong hand - standard open",
                        size_reason
                    ]
                elif tier == 3:
                    if is_late:
                        return f"RAISE ({open_size})", reasons + [
                            "Playable hand in late position",
                            "Position advantage compensates for hand strength"
                        ]
                    else:
                        return "FOLD", reasons + [
                            "Tier 3 hand out of position",
                            "EP open range should be ~10-12% (Tier 1-2)"
                        ]
                elif tier == 4:
                    if hero_position == Position.BTN:
                        return "RAISE (2.2x BB)", reasons + [
                            "Button steal with speculative hand",
                            "BTN opens ~40-50% of hands"
                        ]
                    elif hero_position == Position.CO:
                        return "RAISE (2.2x BB)", reasons + [
                            "CO steal attempt",
                            "CO opens ~25-30% of hands"
                        ]
                    else:
                        return "FOLD", reasons + [
                            "Speculative hand needs position",
                            "Save for better spots"
                        ]
                elif tier == 5:
                    if hero_position == Position.BTN:
                        return "RAISE (2x BB)", reasons + [
                            "Wide button steal",
                            "Minimum sizing to maximize fold equity"
                        ]
                    else:
                        return "FOLD", reasons + [
                            "Marginal hand - only steal from BTN",
                            "Not profitable from other positions"
                        ]
                else:
                    return "FOLD", reasons + [
                        "Trash hand - always fold preflop",
                        "No hand is worth playing without equity"
                    ]
    
    # ============ POSTFLOP ============
    else:
        reasons.append(f"Hand strength: {strength:.0%}")
        reasons.append(f"Round: {current_round.value}")
        
        # Get hand class based on percentile
        # strength is 0-1 where 1 = best hand (royal flush)
        if strength >= 0.95:
            hand_class = "MONSTER"  # Top 5% - sets, straights, flushes, full houses
        elif strength >= 0.85:
            hand_class = "STRONG"   # Top 15% - top pair top kicker, overpairs
        elif strength >= 0.70:
            hand_class = "GOOD"     # Top 30% - top pair weak kicker, second pair
        elif strength >= 0.50:
            hand_class = "MARGINAL" # Middle - third pair, weak draws
        elif strength >= 0.30:
            hand_class = "WEAK"     # Bottom 30-50% - underpairs, gutshots
        else:
            hand_class = "TRASH"    # Bottom 30% - no pair, no draw
        
        reasons.append(f"Hand class: {hand_class}")
        
        # Postflop sizing guide (% of pot):
        # Value bet: 50-75% pot (get called by worse)
        # C-bet bluff: 33-50% pot (risk less with air)
        # Protection: 66-80% pot (charge draws)
        # Raise for value: 2.5-3x their bet
        
        if facing_raise:
            reasons.append(f"Facing {num_raises} bet/raise")
            
            if hand_class == "MONSTER":
                return "RAISE (3x their bet)", reasons + [
                    "Monster hand - raise for max value",
                    "Sizing: 3x their bet to build pot"
                ]
            elif hand_class == "STRONG":
                if num_raises == 1:
                    return "RAISE (2.5x) or CALL", reasons + [
                        "Strong hand - raise thin value or call",
                        "Raise if villain bets weak, call vs strong"
                    ]
                else:
                    return "CALL", reasons + [
                        "Strong but multiple bets - just call",
                        "Re-evaluate on next street"
                    ]
            elif hand_class == "GOOD":
                if num_raises == 1:
                    return "CALL", reasons + [
                        "Good hand vs single bet - call",
                        "Pot odds likely favorable to continue"
                    ]
                else:
                    return "FOLD", reasons + [
                        "Multiple bets = strong hands",
                        "Good hand not strong enough here"
                    ]
            elif hand_class == "MARGINAL":
                return "FOLD", reasons + [
                    "Marginal hand facing aggression",
                    "Don't call bets without equity edge"
                ]
            else:
                return "FOLD", reasons + [
                    "Weak/trash hand facing bet",
                    "No pair, no draw = no reason to continue"
                ]
        else:
            # No action yet - consider betting
            # Check if we were aggressor preflop (simplified - assume yes if in position)
            was_aggressor = is_late  # Simplified assumption
            
            if hand_class == "MONSTER":
                if current_round == Round.FLOP:
                    return "BET (50-66% pot)", reasons + [
                        "Monster on flop - bet for value",
                        "Smaller sizing to keep worse hands in"
                    ]
                else:
                    return "BET (66-80% pot)", reasons + [
                        "Monster on later street - bet larger",
                        "Build pot for river shove"
                    ]
            elif hand_class == "STRONG":
                return "BET (60-75% pot)", reasons + [
                    "Strong hand - bet for value + protection",
                    "Charge draws, get called by worse pairs"
                ]
            elif hand_class == "GOOD":
                if is_late:
                    return "BET (50% pot)", reasons + [
                        "Good hand in position - value bet",
                        "Smaller sizing, fold to big raises"
                    ]
                else:
                    return "CHECK", reasons + [
                        "Good hand out of position",
                        "Check-call or check-raise based on action"
                    ]
            elif hand_class == "MARGINAL":
                return "CHECK", reasons + [
                    "Marginal hand - check for pot control",
                    "See free cards, fold to big bets"
                ]
            else:
                return "CHECK/FOLD", reasons + ["Weak - check, fold to bets"]
    
    return "CHECK", ["Default action"]


# ============ MODELS ============

print("Loading models...")
try:
    RANK_MODEL = tf.keras.models.load_model("rank_model.keras")
    SUIT_MODEL = tf.keras.models.load_model("suit_model.keras")
    print("✓ Models loaded")
except:
    print("✗ Models not found - card recognition disabled")
    RANK_MODEL = None
    SUIT_MODEL = None


# ============ SCREEN & CONFIG ============

SCT = mss.mss()

def get_primary_monitor():
    for i, mon in enumerate(SCT.monitors[1:], 1):
        if mon["left"] == 0 and mon["top"] == 0:
            return i
    return 1

PRIMARY_MONITOR = get_primary_monitor()

def grab_screen():
    return cv2.cvtColor(np.array(SCT.grab(SCT.monitors[PRIMARY_MONITOR])), cv2.COLOR_BGRA2BGR)

DEFAULT_CONFIG = {
    "HERO_RANK_ROIS": [[100, 500, 25, 40, 0], [150, 500, 25, 40, 0]],
    "HERO_SUIT_ROIS": [[100, 540, 20, 30, 0], [150, 540, 20, 30, 0]],
    "BOARD_RANK_ROIS": [
        [400, 300, 25, 40, 0], [480, 300, 25, 40, 0], [560, 300, 25, 40, 0],
        [640, 300, 25, 40, 0], [720, 300, 25, 40, 0]
    ],
    "BOARD_SUIT_ROIS": [
        [400, 340, 20, 30, 0], [480, 340, 20, 30, 0], [560, 340, 20, 30, 0],
        [640, 340, 20, 30, 0], [720, 340, 20, 30, 0]
    ],
    # Player action text regions (where CALL, RAISE, FOLD, CHECK appears) - OCR fallback
    "PLAYER_ACTION_ROIS": [
        [200, 580, 100, 30, 0],  # Seat 0 (Hero) - may not need
        [100, 430, 100, 30, 0],  # Seat 1
        [100, 280, 100, 30, 0],  # Seat 2
        [200, 130, 100, 30, 0],  # Seat 3
        [400, 80, 100, 30, 0],   # Seat 4
        [600, 80, 100, 30, 0],   # Seat 5
        [800, 130, 100, 30, 0],  # Seat 6
        [900, 280, 100, 30, 0],  # Seat 7
        [900, 430, 100, 30, 0],  # Seat 8
    ],
    # Player avatar/fold detection regions (small area on player avatar)
    # When folded, avatar becomes translucent/grayed out - detect by saturation drop
    "PLAYER_FOLD_ROIS": [
        [200, 550, 25, 25, 0],   # Seat 0 (Hero)
        [100, 400, 25, 25, 0],   # Seat 1
        [100, 250, 25, 25, 0],   # Seat 2
        [200, 100, 25, 25, 0],   # Seat 3
        [400, 50, 25, 25, 0],    # Seat 4
        [600, 50, 25, 25, 0],    # Seat 5
        [800, 100, 25, 25, 0],   # Seat 6
        [900, 250, 25, 25, 0],   # Seat 7
        [900, 400, 25, 25, 0],   # Seat 8
    ],
    # Bet amount regions for each player (where bet text appears)
    "PLAYER_BET_ROIS": [
        [200, 620, 80, 25, 0],  # Seat 0 (Hero)
        [100, 470, 80, 25, 0],
        [100, 320, 80, 25, 0],
        [200, 170, 80, 25, 0],
        [400, 120, 80, 25, 0],
        [600, 120, 80, 25, 0],
        [800, 170, 80, 25, 0],
        [900, 320, 80, 25, 0],
        [900, 470, 80, 25, 0],
    ],
    # Pot amount region
    "POT_ROI": [560, 250, 120, 30, 0],
}

def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    return DEFAULT_CONFIG.copy()


# ============ CARD RECOGNITION ============

def extract_roi(img, roi):
    cx, cy, w, h, angle = roi
    x1, y1 = int(cx - w/2), int(cy - h/2)
    x2, y2 = int(cx + w/2), int(cy + h/2)
    ih, iw = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(iw, x2), min(ih, y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((10, 10, 3), dtype=np.uint8)
    return img[y1:y2, x1:x2]


def predict_card(rank_img, suit_img):
    if RANK_MODEL is None or SUIT_MODEL is None:
        return "??"
    if rank_img is None or rank_img.size < 50 or suit_img is None or suit_img.size < 50:
        return "??"
    
    rank_resized = cv2.resize(rank_img, IMG_SIZE_RANK)
    rank_norm = rank_resized.astype(np.float32) / 255.0
    rank_pred = RANK_MODEL.predict(np.expand_dims(rank_norm, 0), verbose=0)[0]
    rank_idx = np.argmax(rank_pred)
    rank_conf = rank_pred[rank_idx]
    
    suit_resized = cv2.resize(suit_img, IMG_SIZE_SUIT)
    suit_norm = suit_resized.astype(np.float32) / 255.0
    suit_pred = SUIT_MODEL.predict(np.expand_dims(suit_norm, 0), verbose=0)[0]
    suit_idx = np.argmax(suit_pred)
    suit_conf = suit_pred[suit_idx]
    
    if rank_conf > 0.5 and suit_conf > 0.5:
        return f"{RANK_CLASSES[rank_idx]}{SUIT_CLASSES[suit_idx]}"
    return "??"


def is_card_present(img, debug=False):
    """Check if a card is present by detecting GREEN FELT.
    
    Green felt = NO card
    NOT green (white card background) = card IS present
    """
    if img is None or img.size < 50:
        return False
    
    b, g, r = cv2.split(img)
    
    b_mean = np.mean(b)
    g_mean = np.mean(g)
    r_mean = np.mean(r)
    
    # Cards have WHITE backgrounds (high R, G, B all similar and bright)
    # Green felt has G as the highest channel
    # Check if it looks like a card (bright white) vs green felt
    
    brightness = (r_mean + g_mean + b_mean) / 3
    
    # Card = bright (white background, brightness > 150)
    # Green felt = G is highest channel AND not bright white
    is_bright_card = brightness > 120  # Cards have white/light backgrounds
    is_green_felt = (g_mean > r_mean) and (g_mean > b_mean) and (brightness < 120)
    
    if debug:
        print(f"  R={r_mean:.0f} G={g_mean:.0f} B={b_mean:.0f} bright={brightness:.0f} → {'CARD' if is_bright_card else 'FELT'}")
    
    # Card present if bright (white card background)
    return is_bright_card


def read_cards(frame, rank_rois, suit_rois, check_presence=False):
    """Read cards. If check_presence=True, return '--' for empty slots."""
    cards = []
    for r_roi, s_roi in zip(rank_rois, suit_rois):
        rank_img = extract_roi(frame, r_roi)
        suit_img = extract_roi(frame, s_roi)
        
        if check_presence:
            # Check if card is actually present (not empty slot)
            if not is_card_present(rank_img) and not is_card_present(suit_img):
                cards.append("--")  # Empty slot
                continue
        
        cards.append(predict_card(rank_img, suit_img))
    return cards


def count_visible_board_cards(board_cards):
    """Count how many board cards are visible (not empty)."""
    return sum(1 for c in board_cards if c != "--" and c != "??")


# ============ BET AMOUNT OCR ============

def parse_bet_amount(text: str) -> str:
    """Parse bet amount from OCR text (310K, 2M, 1B, 5.5M format)."""
    if not text:
        return ""
    
    # Clean up text
    text = text.strip().upper()
    text = re.sub(r'[^0-9.KMBT]', '', text)
    
    # Match patterns like 310K, 2M, 1.5B, 5.33M
    match = re.search(r'([\d.]+)\s*([KMBT])?', text)
    if match:
        number = match.group(1)
        suffix = match.group(2) or ''
        return f"{number}{suffix}"
    
    return text if text else ""


def ocr_bet_amount(frame, roi) -> str:
    """Read bet amount from screen region using OCR."""
    img = extract_roi(frame, roi)
    if img.size < 50:
        return ""
    
    # Preprocess for OCR
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    try:
        text = pytesseract.image_to_string(thresh, config='--psm 7 -c tessedit_char_whitelist=0123456789.KMBTkmbt')
        return parse_bet_amount(text)
    except:
        return ""


def ocr_player_action(frame, roi) -> tuple:
    """Detect player action (CALL, RAISE, CHECK, ALL IN) from screen region.
    Returns (Action or None, raw_ocr_text)
    Uses fuzzy matching to handle OCR errors.
    """
    img = extract_roi(frame, roi)
    if img.size < 50:
        return None, ""
    
    # Preprocess for OCR
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    try:
        text = pytesseract.image_to_string(thresh, config='--psm 7').upper().strip()
        raw_text = text[:15] if text else ""  # Truncate for display
        
        # Remove spaces and common OCR errors
        clean = text.replace(" ", "").replace("-", "").replace("_", "")
        
        # IMPORTANT: Check CALL before ALL-IN since "CALL" contains "ALL"
        # Use more specific matching
        
        # Check for CALL first (most common confusion)
        if "CALL" in clean or clean in ["CAL", "CALI", "CALLL", "CLL", "CAUL"]:
            return Action.CALL, raw_text
        
        # Check for CHECK
        if "CHECK" in clean or clean in ["CHEK", "CHCK", "CHK", "CHECX"]:
            return Action.CHECK, raw_text
        
        # Check for RAISE/BET
        if "RAISE" in clean or "BET" in clean or clean in ["RAIS", "RAISC", "BETT"]:
            return Action.RAISE, raw_text
        
        # Check for ALL-IN (must be more specific - "ALLIN" not just "ALL")
        if "ALLIN" in clean or "ALL1N" in clean or clean in ["ALLN", "ALIIN"]:
            return Action.ALL_IN, raw_text
        
        # Last resort: check if starts with specific letters
        if clean.startswith("CA") and len(clean) >= 3:
            return Action.CALL, raw_text
        if clean.startswith("CH") and len(clean) >= 3:
            return Action.CHECK, raw_text
        if clean.startswith("RA") or clean.startswith("BE"):
            return Action.RAISE, raw_text
        
        return None, raw_text
    except Exception as e:
        return None, f"ERR:{e}"


def detect_all_player_actions(frame, action_rois, bet_rois):
    """Detect actions for all players.
    Returns list of (action, bet_amount, ocr_debug_text)
    """
    actions = []
    for i in range(9):
        if i < len(action_rois):
            action, ocr_text = ocr_player_action(frame, action_rois[i])
            bet = ""
            if action in [Action.RAISE, Action.CALL, Action.ALL_IN] and i < len(bet_rois):
                bet = ocr_bet_amount(frame, bet_rois[i])
            actions.append((action, bet, ocr_text))
        else:
            actions.append((None, "", ""))
    return actions


def get_region_stats(frame, roi) -> tuple:
    """Get average saturation and brightness of a region."""
    img = extract_roi(frame, roi)
    if img.size < 50:
        return 0, 0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    saturation = float(np.mean(hsv[:, :, 1]))
    brightness = float(np.mean(hsv[:, :, 2]))
    return saturation, brightness


class FoldDetector:
    """Detects folds by monitoring saturation/brightness CHANGES from baseline."""
    
    def __init__(self):
        # Baseline stats for each seat: {seat: (saturation, brightness)}
        self.baselines = {}
        self.sat_threshold = 4     # Saturation drop threshold (very sensitive!)
        self.bright_threshold = 10  # Brightness change threshold (very sensitive!)
    
    def capture_baseline(self, seat: int, saturation: float, brightness: float):
        """Store baseline stats for a player. Updates to highest saturation seen."""
        if saturation > 5 or brightness > 20:  # Lower threshold to capture more
            if seat in self.baselines:
                old_sat, old_bright = self.baselines[seat]
                # Keep the HIGHER saturation (more colorful = definitely active)
                if saturation > old_sat:
                    self.baselines[seat] = (saturation, brightness)
                    print(f"Seat {seat} baseline updated: sat={saturation:.1f}, bright={brightness:.1f}")
            else:
                self.baselines[seat] = (saturation, brightness)
                print(f"Seat {seat} baseline: sat={saturation:.1f}, bright={brightness:.1f}")
    
    def check_fold(self, seat: int, current_sat: float, current_bright: float) -> tuple:
        """Check if player has folded based on stat changes.
        Returns (is_folded, change_info)
        """
        if seat not in self.baselines:
            return False, ""
        
        base_sat, base_bright = self.baselines[seat]
        sat_drop = base_sat - current_sat
        bright_change = abs(base_bright - current_bright)
        
        # Fold detected if ANY of these (very sensitive):
        # 1. Saturation dropped >4, OR
        # 2. Brightness changed >10, OR
        # 3. Combined change is significant (sat_drop + bright_change > 12)
        is_folded = (sat_drop > self.sat_threshold) or \
                    (bright_change > self.bright_threshold) or \
                    (sat_drop > 2 and bright_change > 5) or \
                    (sat_drop + bright_change > 12)
        
        change_info = f"sat:{sat_drop:.1f}, bright:{bright_change:.1f}"
        return is_folded, change_info
    
    def reset_for_new_hand(self):
        """Clear baselines for new hand."""
        self.baselines.clear()


# Global fold detector instance
FOLD_DETECTOR = FoldDetector()


# ============ MAIN TRACKER GUI ============

class PokerTrackerGUI:
    def __init__(self):
        self.config = load_config()
        self.state = GameState()
        self.state.players = [Player(seat=i, is_hero=(i==0)) for i in range(9)]
        self.running = True
        
        # Create main window
        self.root = tk.Tk()
        self.root.title("Poker Tracker")
        self.root.geometry("700x920")
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#1a1a2e")
        
        self.build_ui()
        self.start_capture_thread()
        
        # Hotkeys
        keyboard.add_hotkey('r', self.reset_hand)
        keyboard.add_hotkey('a', self.show_advice)
        keyboard.add_hotkey('esc', self.quit)
        
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
    
    def build_ui(self):
        # Style
        style = ttk.Style()
        style.theme_use('clam')
        
        # Title
        title = tk.Label(self.root, text="♠ POKER TRACKER ♥", 
                        font=("Arial", 18, "bold"), fg="#00ff88", bg="#1a1a2e")
        title.pack(pady=10)
        
        # Cards Frame
        cards_frame = tk.Frame(self.root, bg="#1a1a2e")
        cards_frame.pack(fill="x", padx=10, pady=5)
        
        tk.Label(cards_frame, text="YOUR HAND:", font=("Arial", 12, "bold"),
                fg="white", bg="#1a1a2e").pack(anchor="w")
        self.hero_cards_label = tk.Label(cards_frame, text="?? ??", 
                                         font=("Courier", 24, "bold"),
                                         fg="#00ff00", bg="#1a1a2e")
        self.hero_cards_label.pack(anchor="w")
        
        tk.Label(cards_frame, text="BOARD:", font=("Arial", 12, "bold"),
                fg="white", bg="#1a1a2e").pack(anchor="w", pady=(10,0))
        self.board_label = tk.Label(cards_frame, text="-- -- -- -- --",
                                    font=("Courier", 20, "bold"),
                                    fg="#ffff00", bg="#1a1a2e")
        self.board_label.pack(anchor="w")
        
        # Pot
        pot_frame = tk.Frame(self.root, bg="#1a1a2e")
        pot_frame.pack(fill="x", padx=10, pady=5)
        tk.Label(pot_frame, text="POT:", font=("Arial", 12, "bold"),
                fg="white", bg="#1a1a2e").pack(side="left")
        self.pot_label = tk.Label(pot_frame, text="0", font=("Arial", 16, "bold"),
                                  fg="#ff9900", bg="#1a1a2e")
        self.pot_label.pack(side="left", padx=10)
        tk.Button(pot_frame, text="Read Pot", command=self.read_pot,
                 bg="#444", fg="white").pack(side="left")
        
        # Round
        round_frame = tk.Frame(self.root, bg="#1a1a2e")
        round_frame.pack(fill="x", padx=10, pady=5)
        tk.Label(round_frame, text="ROUND:", font=("Arial", 12, "bold"),
                fg="white", bg="#1a1a2e").pack(side="left")
        self.round_label = tk.Label(round_frame, text="Pre-Flop",
                                    font=("Arial", 14), fg="cyan", bg="#1a1a2e")
        self.round_label.pack(side="left", padx=10)
        
        # Button position
        btn_frame = tk.Frame(self.root, bg="#1a1a2e")
        btn_frame.pack(fill="x", padx=10, pady=5)
        tk.Label(btn_frame, text="BUTTON:", font=("Arial", 12, "bold"),
                fg="white", bg="#1a1a2e").pack(side="left")
        self.btn_var = tk.IntVar(value=0)
        for i in range(9):
            rb = tk.Radiobutton(btn_frame, text=str(i), variable=self.btn_var, value=i,
                               bg="#1a1a2e", fg="white", selectcolor="#333",
                               command=self.update_positions)
            rb.pack(side="left")
        
        # Separator
        ttk.Separator(self.root, orient="horizontal").pack(fill="x", pady=10)
        
        # Players Frame
        tk.Label(self.root, text="PLAYERS", font=("Arial", 14, "bold"),
                fg="white", bg="#1a1a2e").pack()
        
        self.player_frames = []
        players_container = tk.Frame(self.root, bg="#1a1a2e")
        players_container.pack(fill="both", expand=True, padx=10)
        
        for i in range(9):
            pf = tk.Frame(players_container, bg="#2a2a4e", relief="ridge", bd=1)
            pf.pack(fill="x", pady=2)
            
            # Seat label
            seat_label = tk.Label(pf, text=f"{'>> YOU' if i==0 else f'Seat {i}'}",
                                 font=("Arial", 10, "bold"),
                                 fg="#00ff00" if i==0 else "white",
                                 bg="#2a2a4e", width=10)
            seat_label.pack(side="left", padx=5)
            
            # Position label
            pos_label = tk.Label(pf, text="---", font=("Arial", 9),
                                fg="cyan", bg="#2a2a4e", width=6)
            pos_label.pack(side="left")
            
            # Action buttons - simplified: just FOLD and RAISE
            # Everyone else is assumed CHECK/CALL
            tk.Button(pf, text="FOLD", font=("Arial", 9, "bold"), width=5,
                     bg="#666666", fg="white",
                     command=lambda s=i: self.mark_fold(s)).pack(side="left", padx=2)
            tk.Button(pf, text="RAISE", font=("Arial", 9, "bold"), width=5,
                     bg="#cc2222", fg="white",
                     command=lambda s=i: self.mark_raise(s)).pack(side="left", padx=2)
            tk.Button(pf, text="∅", font=("Arial", 9), width=2,
                     bg="#333355", fg="white",
                     command=lambda s=i: self.toggle_empty(s)).pack(side="left", padx=1)
            
            # Action/Bet display
            action_label = tk.Label(pf, text="Waiting", font=("Arial", 9),
                                   fg="gray", bg="#2a2a4e", width=10)
            action_label.pack(side="left", padx=3)
            
            bet_label = tk.Label(pf, text="", font=("Arial", 9, "bold"),
                                fg="#ff9900", bg="#2a2a4e", width=8)
            bet_label.pack(side="left")
            
            # OCR debug label - shows raw OCR text
            ocr_debug_label = tk.Label(pf, text="", font=("Arial", 7),
                                      fg="#888888", bg="#2a2a4e", width=15, anchor="w")
            ocr_debug_label.pack(side="left", padx=3)
            
            self.player_frames.append({
                'frame': pf,
                'pos_label': pos_label,
                'action_label': action_label,
                'bet_label': bet_label,
                'ocr_debug': ocr_debug_label
            })
        
        # Debug image display
        debug_frame = tk.Frame(self.root, bg="#1a1a2e")
        debug_frame.pack(fill="x", padx=10, pady=5)
        
        tk.Label(debug_frame, text="CAPTURED IMAGES:", font=("Arial", 10, "bold"),
                fg="white", bg="#1a1a2e").pack(anchor="w")
        
        # Canvas for debug images
        self.debug_canvas = tk.Canvas(debug_frame, width=650, height=80, bg="#000000", highlightthickness=1, highlightbackground="gray")
        self.debug_canvas.pack(pady=5)
        
        # Bottom buttons
        bottom_frame = tk.Frame(self.root, bg="#1a1a2e")
        bottom_frame.pack(fill="x", padx=10, pady=10)
        
        tk.Button(bottom_frame, text="🔄 RESCAN", font=("Arial", 11, "bold"),
                 bg="#0066aa", fg="white", command=self.manual_rescan).pack(side="left", padx=5)
        tk.Button(bottom_frame, text="NEW HAND (R)", font=("Arial", 11, "bold"),
                 bg="#005500", fg="white", command=self.reset_hand).pack(side="left", padx=5)
        tk.Button(bottom_frame, text="🎯 ADVISE (A)", font=("Arial", 11, "bold"),
                 bg="#9900cc", fg="white", command=self.show_advice).pack(side="left", padx=5)
        
        # Auto-detect toggle (OFF by default - using manual buttons)
        self.auto_detect_actions = False
        self.auto_btn = tk.Button(bottom_frame, text="🤖 AUTO-OCR", font=("Arial", 9),
                                  bg="#333333", fg="white", command=self.toggle_auto_detect)
        self.auto_btn.pack(side="left", padx=3)
        
        # Status label
        self.status_label = tk.Label(bottom_frame, text="", font=("Arial", 9),
                                    fg="#888888", bg="#1a1a2e")
        self.status_label.pack(side="left", padx=10)
        
        tk.Button(bottom_frame, text="QUIT (Esc)", font=("Arial", 11),
                 bg="#550000", fg="white", command=self.quit).pack(side="right", padx=5)
        
        # Advice display area
        self.advice_frame = tk.Frame(self.root, bg="#1a1a2e")
        self.advice_frame.pack(fill="x", padx=10, pady=5)
        
        self.advice_action = tk.Label(self.advice_frame, text="Press 'A' or click ADVISE for suggestion",
                                     font=("Arial", 16, "bold"), fg="#888888", bg="#1a1a2e")
        self.advice_action.pack(anchor="w")
        
        self.advice_reason = tk.Label(self.advice_frame, text="",
                                     font=("Arial", 10), fg="#666666", bg="#1a1a2e",
                                     wraplength=500, justify="left")
        self.advice_reason.pack(anchor="w")
    
    def mark_fold(self, seat: int):
        """Mark player as folded."""
        player = self.state.players[seat]
        if player.is_empty:
            return
        player.current_action = Action.FOLD
        player.is_active = False
        
        # Record in state
        self.state.record_action(seat, Action.FOLD)
        
        # Infer others as CHECK/CALL
        self.infer_passive_actions()
        self.update_all_displays()
    
    def mark_raise(self, seat: int):
        """Mark player as raised and auto-read their bet amount."""
        player = self.state.players[seat]
        if player.is_empty:
            return
        player.current_action = Action.RAISE
        
        # Auto-read bet amount
        frame = grab_screen()
        bet_rois = self.config.get("PLAYER_BET_ROIS", DEFAULT_CONFIG["PLAYER_BET_ROIS"])
        if seat < len(bet_rois):
            bet = ocr_bet_amount(frame, bet_rois[seat])
            player.bet_amount = bet if bet else "?"
        
        # Record in state
        self.state.record_action(seat, Action.RAISE, player.bet_amount)
        
        # Infer others as CHECK/CALL
        self.infer_passive_actions()
        self.update_all_displays()
    
    def infer_passive_actions(self):
        """Infer CHECK/CALL for active players who haven't acted yet.
        - If someone raised this round → others are CALL
        - If no one raised → others are CHECK
        """
        has_raise = self.state.raise_count_this_round > 0
        
        for player in self.state.players:
            if player.is_empty or not player.is_active:
                continue
            if player.is_hero:
                continue  # Don't infer hero's action
            if player.current_action == Action.WAITING:
                # Still waiting - infer based on whether there's a raise
                if has_raise:
                    player.current_action = Action.CALL
                else:
                    player.current_action = Action.CHECK
    
    def set_action(self, seat: int, action: Action):
        """Generic action setter (kept for compatibility)."""
        player = self.state.players[seat]
        if player.is_empty:
            return
        player.current_action = action
        if action == Action.FOLD:
            player.is_active = False
        self.state.record_action(seat, action)
        self.update_player_display(seat)
    
    def toggle_empty(self, seat: int):
        """Toggle seat between empty and active."""
        if seat == 0:
            return  # Can't empty your own seat
        player = self.state.players[seat]
        player.is_empty = not player.is_empty
        if player.is_empty:
            player.current_action = Action.WAITING
            player.is_active = False
            player.bet_amount = ""
            player.position = None
        else:
            player.is_active = True
        self.state.assign_positions()  # Recalculate positions
        self.update_all_displays()
    
    def read_pot(self):
        frame = grab_screen()
        pot_roi = self.config.get("POT_ROI", DEFAULT_CONFIG["POT_ROI"])
        pot = ocr_bet_amount(frame, pot_roi)
        self.state.pot_amount = pot if pot else "0"
        self.pot_label.config(text=self.state.pot_amount)
    
    def update_all_displays(self):
        """Update all player displays."""
        for i in range(9):
            self.update_player_display(i)
    
    def update_player_display(self, seat: int):
        player = self.state.players[seat]
        pf = self.player_frames[seat]
        
        # Handle empty seat
        if player.is_empty:
            pf['pos_label'].config(text="---", fg="gray")
            pf['action_label'].config(text="[EMPTY]", fg="#555555")
            pf['bet_label'].config(text="")
            pf['frame'].config(bg="#151525")  # Darker background
            return
        else:
            pf['frame'].config(bg="#2a2a4e")  # Normal background
        
        # Position
        pos_str = player.position.value if player.position else "---"
        pf['pos_label'].config(text=pos_str, fg="cyan")
        
        # Action
        action_colors = {
            Action.WAITING: "gray",
            Action.FOLD: "#666666",
            Action.CHECK: "#00cc00",
            Action.CALL: "#00cc00",
            Action.BET: "#cc8800",
            Action.RAISE: "#cc2222",
            Action.ALL_IN: "#ff0000"
        }
        pf['action_label'].config(text=player.current_action.value,
                                  fg=action_colors.get(player.current_action, "white"))
        
        # Bet
        pf['bet_label'].config(text=player.bet_amount)
        
        # Dim if folded
        bg = "#1a1a1a" if not player.is_active else "#2a2a4e"
        pf['frame'].config(bg=bg)
        for widget in pf['frame'].winfo_children():
            if isinstance(widget, tk.Label):
                widget.config(bg=bg)
    
    def update_positions(self):
        self.state.button_seat = self.btn_var.get()
        self.state.assign_positions()
        for i in range(9):
            self.update_player_display(i)
    
    def manual_rescan(self):
        """Manually trigger a rescan of cards."""
        print("Manual rescan triggered...")
        try:
            import mss
            with mss.mss() as sct:
                # Find primary monitor (at 0,0)
                monitor = sct.monitors[1]
                for mon in sct.monitors[1:]:
                    if mon["left"] == 0 and mon["top"] == 0:
                        monitor = mon
                        break
                frame = cv2.cvtColor(np.array(sct.grab(monitor)), cv2.COLOR_BGRA2BGR)
            
            # Read cards (check_presence=True for board to detect empty slots)
            self.state.hero_cards = read_cards(
                frame,
                self.config.get("HERO_RANK_ROIS", DEFAULT_CONFIG["HERO_RANK_ROIS"]),
                self.config.get("HERO_SUIT_ROIS", DEFAULT_CONFIG["HERO_SUIT_ROIS"]),
                check_presence=False  # Hero cards always present
            )
            
            board_rank_rois = self.config.get("BOARD_RANK_ROIS", DEFAULT_CONFIG["BOARD_RANK_ROIS"])
            board_suit_rois = self.config.get("BOARD_SUIT_ROIS", DEFAULT_CONFIG["BOARD_SUIT_ROIS"])
            
            self.state.board_cards = read_cards(
                frame,
                board_rank_rois,
                board_suit_rois,
                check_presence=True  # Board cards may be empty
            )
            
            # Determine round based on visible cards
            visible_count = count_visible_board_cards(self.state.board_cards)
            if visible_count == 0:
                new_round = Round.PREFLOP
            elif visible_count == 3:
                new_round = Round.FLOP
            elif visible_count == 4:
                new_round = Round.TURN
            else:
                new_round = Round.RIVER
            
            # Check for round change and reset actions
            if new_round != self.state.round:
                self.state.on_round_change(new_round)
            self.state.round = new_round
            
            # Update display
            self.update_card_display()
            
            # Update debug images
            self.update_debug_images(frame)
            
            print(f"Scanned: Hand={self.state.hero_cards}, Board={self.state.board_cards}")
            
        except Exception as e:
            print(f"Rescan error: {e}")
    
    def update_debug_images(self, frame):
        """Show captured card regions in debug canvas."""
        try:
            from PIL import Image, ImageTk
            
            self.debug_canvas.delete("all")
            
            # Get all ROIs
            hero_rank_rois = self.config.get("HERO_RANK_ROIS", DEFAULT_CONFIG["HERO_RANK_ROIS"])
            hero_suit_rois = self.config.get("HERO_SUIT_ROIS", DEFAULT_CONFIG["HERO_SUIT_ROIS"])
            board_rank_rois = self.config.get("BOARD_RANK_ROIS", DEFAULT_CONFIG["BOARD_RANK_ROIS"])
            board_suit_rois = self.config.get("BOARD_SUIT_ROIS", DEFAULT_CONFIG["BOARD_SUIT_ROIS"])
            
            x_offset = 5
            self.debug_photos = []  # Keep references to prevent garbage collection
            
            # Hero cards (2)
            self.debug_canvas.create_text(x_offset, 5, text="HAND:", fill="lime", anchor="nw", font=("Arial", 8))
            x_offset += 35
            for i in range(2):
                rank_img = extract_roi(frame, hero_rank_rois[i])
                suit_img = extract_roi(frame, hero_suit_rois[i])
                
                # Combine rank and suit
                if rank_img.size > 0 and suit_img.size > 0:
                    rank_img = cv2.resize(rank_img, (20, 30))
                    suit_img = cv2.resize(suit_img, (20, 20))
                    combined = np.vstack([rank_img, suit_img])
                    combined = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(combined)
                    photo = ImageTk.PhotoImage(img)
                    self.debug_photos.append(photo)
                    self.debug_canvas.create_image(x_offset, 15, image=photo, anchor="nw")
                x_offset += 25
            
            # Board cards (5)
            x_offset += 10
            self.debug_canvas.create_text(x_offset, 5, text="BOARD:", fill="yellow", anchor="nw", font=("Arial", 8))
            x_offset += 45
            for i in range(5):
                rank_img = extract_roi(frame, board_rank_rois[i])
                suit_img = extract_roi(frame, board_suit_rois[i])
                
                # Check if card is present using color detection
                card_present = is_card_present(rank_img) or is_card_present(suit_img)
                
                if rank_img.size > 0 and suit_img.size > 0:
                    rank_img = cv2.resize(rank_img, (20, 30))
                    suit_img = cv2.resize(suit_img, (20, 20))
                    combined = np.vstack([rank_img, suit_img])
                    
                    # Gray out empty slots
                    if not card_present:
                        combined = cv2.cvtColor(combined, cv2.COLOR_BGR2GRAY)
                        combined = cv2.cvtColor(combined, cv2.COLOR_GRAY2RGB)
                    else:
                        combined = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
                    
                    img = Image.fromarray(combined)
                    photo = ImageTk.PhotoImage(img)
                    self.debug_photos.append(photo)
                    self.debug_canvas.create_image(x_offset, 15, image=photo, anchor="nw")
                x_offset += 25
                
        except Exception as e:
            print(f"Debug image error: {e}")
    
    def reset_hand(self):
        self.state.reset_for_new_hand()
        self.pot_label.config(text="0")
        # Reset fold detector baselines for new hand
        FOLD_DETECTOR.reset_for_new_hand()
        # Update button position in UI
        self.btn_var.set(self.state.button_seat)
        self.state.assign_positions()
        for i in range(9):
            self.update_player_display(i)
        print(f"Hand reset! Button moved to seat {self.state.button_seat}")
    
    def start_capture_thread(self):
        def capture_loop():
            # Create mss instance in this thread (mss is thread-local)
            import mss
            thread_sct = mss.mss()
            
            # Find primary monitor (at 0,0)
            primary_monitor = thread_sct.monitors[1]
            for mon in thread_sct.monitors[1:]:
                if mon["left"] == 0 and mon["top"] == 0:
                    primary_monitor = mon
                    break
            
            def grab():
                return cv2.cvtColor(np.array(thread_sct.grab(primary_monitor)), cv2.COLOR_BGRA2BGR)
            
            while self.running:
                try:
                    frame = grab()
                    
                    # Read cards (check_presence=True for board to detect empty slots)
                    self.state.hero_cards = read_cards(
                        frame,
                        self.config.get("HERO_RANK_ROIS", DEFAULT_CONFIG["HERO_RANK_ROIS"]),
                        self.config.get("HERO_SUIT_ROIS", DEFAULT_CONFIG["HERO_SUIT_ROIS"]),
                        check_presence=False  # Hero cards always present
                    )
                    self.state.board_cards = read_cards(
                        frame,
                        self.config.get("BOARD_RANK_ROIS", DEFAULT_CONFIG["BOARD_RANK_ROIS"]),
                        self.config.get("BOARD_SUIT_ROIS", DEFAULT_CONFIG["BOARD_SUIT_ROIS"]),
                        check_presence=True  # Board cards may be empty
                    )
                    
                    # Determine round based on visible cards (color detection, not NN)
                    visible_count = count_visible_board_cards(self.state.board_cards)
                    if visible_count == 0:
                        new_round = Round.PREFLOP
                    elif visible_count == 3:
                        new_round = Round.FLOP
                    elif visible_count == 4:
                        new_round = Round.TURN
                    else:
                        new_round = Round.RIVER
                    
                    # Check for round change and reset actions
                    if new_round != self.state.round:
                        self.state.on_round_change(new_round)
                        self.root.after(0, self.update_all_displays)
                    self.state.round = new_round
                    
                    # Auto-detect FOLDS by monitoring saturation/brightness CHANGES
                    fold_rois = self.config.get("PLAYER_FOLD_ROIS", DEFAULT_CONFIG.get("PLAYER_FOLD_ROIS", []))
                    if fold_rois:
                        folds_detected = False
                        for i, roi in enumerate(fold_rois):
                            if i == 0:  # Skip hero
                                continue
                            if i >= len(fold_rois):
                                continue
                            player = self.state.players[i]
                            if player.is_empty:
                                continue
                            
                            current_sat, current_bright = get_region_stats(frame, roi)
                            
                            # If player is active, capture/update baseline
                            if player.is_active and player.current_action != Action.FOLD:
                                if i not in FOLD_DETECTOR.baselines:
                                    # First time seeing this player - capture baseline
                                    FOLD_DETECTOR.capture_baseline(i, current_sat, current_bright)
                                else:
                                    # Check for fold (stat changes)
                                    is_folded, change_info = FOLD_DETECTOR.check_fold(i, current_sat, current_bright)
                                    if is_folded:
                                        player.current_action = Action.FOLD
                                        player.is_active = False
                                        self.state.record_action(i, Action.FOLD)
                                        folds_detected = True
                                        print(f"Auto-FOLD: Seat {i} ({change_info})")
                        
                        if folds_detected:
                            self.root.after(0, self.update_all_displays)
                    
                    # Auto-detect player actions via OCR if enabled
                    if getattr(self, 'auto_detect_actions', False):
                        action_rois = self.config.get("PLAYER_ACTION_ROIS", DEFAULT_CONFIG["PLAYER_ACTION_ROIS"])
                        bet_rois = self.config.get("PLAYER_BET_ROIS", DEFAULT_CONFIG["PLAYER_BET_ROIS"])
                        detected = detect_all_player_actions(frame, action_rois, bet_rois)
                        
                        # Store OCR debug text for display
                        ocr_debug_texts = []
                        
                        for i, (action, bet, ocr_text) in enumerate(detected):
                            ocr_debug_texts.append(ocr_text)
                            if i == 0:  # Skip hero
                                continue
                            player = self.state.players[i]
                            if player.is_empty:
                                continue
                            if action is not None:
                                player.current_action = action
                                if bet:
                                    player.bet_amount = bet
                                # FOLD removed - game doesn't show fold text
                        
                        # Update OCR debug labels (thread-safe)
                        def update_ocr_debug(texts):
                            for i, text in enumerate(texts):
                                if i < len(self.player_frames):
                                    self.player_frames[i]['ocr_debug'].config(text=text)
                        
                        self.root.after(0, lambda t=ocr_debug_texts: update_ocr_debug(t))
                        self.root.after(0, self.update_all_displays)
                        
                        # Count detected actions for status
                        detected_count = sum(1 for a, b, t in detected if a is not None)
                        status = f"Scanned: {detected_count} actions | Round: {self.state.round.value}"
                        self.root.after(0, lambda s=status: self.status_label.config(text=s))
                    
                    # Also auto-read pot
                    if getattr(self, 'auto_detect_actions', False):
                        pot_roi = self.config.get("POT_ROI", DEFAULT_CONFIG["POT_ROI"])
                        pot = ocr_bet_amount(frame, pot_roi)
                        if pot:
                            self.state.pot_amount = pot
                            self.root.after(0, lambda p=pot: self.pot_label.config(text=p))
                    
                    # Update UI (thread-safe)
                    self.root.after(0, self.update_card_display)
                    self.root.after(0, lambda f=frame: self.update_debug_images(f))
                    
                except Exception as e:
                    print(f"Capture error: {e}")
                
                import time
                time.sleep(0.2)  # Scan every 0.2 seconds for very responsive fold detection
            
            thread_sct.close()
        
        thread = threading.Thread(target=capture_loop, daemon=True)
        thread.start()
    
    def update_card_display(self):
        hero_str = " ".join(self.state.hero_cards) if self.state.hero_cards else "?? ??"
        self.hero_cards_label.config(text=hero_str)
        
        board_str = " ".join(self.state.board_cards) if self.state.board_cards else "-- -- -- -- --"
        self.board_label.config(text=board_str)
        
        self.round_label.config(text=self.state.round.value)
    
    def toggle_auto_detect(self):
        """Toggle automatic action detection."""
        self.auto_detect_actions = not self.auto_detect_actions
        if self.auto_detect_actions:
            self.auto_btn.config(text="🤖 AUTO: ON", bg="#008800")
            print("Auto-detection ENABLED - reading player actions from screen")
        else:
            self.auto_btn.config(text="🤖 AUTO: OFF", bg="#333333")
            print("Auto-detection DISABLED - manual mode")
    
    def show_advice(self):
        """Get and display strategy advice."""
        try:
            action, reasons = get_strategy_advice(self.state)
            
            # Color based on action
            color_map = {
                "FOLD": "#cc2222",
                "CHECK": "#228822", 
                "CALL": "#00cc00",
                "RAISE": "#cc8800",
                "BET": "#cc8800",
            }
            
            # Find matching color
            color = "#ffffff"
            for key, c in color_map.items():
                if key in action.upper():
                    color = c
                    break
            
            self.advice_action.config(text=f"➤ {action}", fg=color)
            self.advice_reason.config(text=" | ".join(reasons), fg="#aaaaaa")
            
            print(f"\n{'='*40}")
            print(f"ADVICE: {action}")
            for r in reasons:
                print(f"  • {r}")
            print(f"{'='*40}\n")
            
        except Exception as e:
            self.advice_action.config(text=f"Error: {e}", fg="red")
            print(f"Advice error: {e}")
    
    def quit(self):
        self.running = False
        keyboard.unhook_all()
        self.root.destroy()
    
    def run(self):
        print("="*50)
        print("POKER TRACKER - Interactive")
        print("="*50)
        print("Click buttons to mark player actions")
        print("Click 'Read$' to OCR bet amounts")
        print("R = Reset hand | Esc = Exit")
        print("="*50)
        
        self.update_positions()
        self.root.mainloop()


def main():
    app = PokerTrackerGUI()
    app.run()


if __name__ == "__main__":
    main()
