#!/usr/bin/env python3
"""
Comprehensive Training Data Generator for Valorant Sentiment Analysis
Generates thousands of balanced samples per class with Valorant-specific vocabulary
"""

import json
import random
import logging
import time
import re
from typing import List, Dict, Any
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_generation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# MASSIVELY EXPANDED VOCABULARY

# Agents (with variations and abbreviations)
AGENTS = [
    # Standard names
    "jett", "sage", "phoenix", "sova", "viper", "cypher", "reyna", "killjoy",
    "breach", "omen", "brimstone", "raze", "skye", "yoru", "astra", "kay/o",
    "chamber", "neon", "fade", "harbor", "gekko", "deadlock", "iso", "clove", 
    "vyse", "tejo", "waylay",
    # Common abbreviations/nicknames
    "kj", "kayo", "brim", "phx", "vipe", "cyph", "rey", "sova", "omen", "breach",
    "raze", "skye", "astra", "chamber", "neon", "fade", "harbor", "gekko", "dl",
    "deadlock", "iso", "clove", "vyse"
]

MAPS = [
    "bind", "haven", "split", "ascent", "icebox", "breeze", "fracture", "pearl",
    "lotus", "sunset", "abyss", "corrode"
]

# Weapons with variations
WEAPONS = [
    # Primary
    "vandal", "phantom", "operator", "sheriff", "ghost", "spectre", "stinger",
    "bucky", "judge", "ares", "odin", "bulldog", "guardian", "marshal", "classic", "outlaw",
    # Abbreviations
    "op", "van", "phan", "sher", "spec", "sting", "buck", "judg", "mars", "class",
    # Slang
    "rifle", "sniper", "pistol", "shotgun", "smg", "lmg", "eco gun", "force gun"
]

# COMPREHENSIVE BASE SAMPLES (200+ per class)

# Positive base samples - 200+ unique patterns
POSITIVE_BASE_SAMPLES = [
    # Basic praise
    "nice shot bro", "good job team", "well played everyone", "awesome clutch man",
    "great round guys", "solid hold there", "nice trade", "thanks for the res sage",
    "good smoke brim", "reyna you're cracked", "gj team", "wp guys", "good half",
    "nice try we got this next round", "close one good effort", "nt man",
    "my bad sorry about that", "ill flash for you next push", "rotating to help b",
    "good comms guys", "perfect shot", "excellent play", "beautiful clutch",
    "amazing ace", "incredible save", "sick headshot", "nasty spray", "clean frag",
    
    # Tactical questions and coordination (NEW - addressing misclassification)
    "can we go b this round", "can we go a this round", "can we go mid this round",
    "let's go aid this round", "let's go b this round", "let's go a this round",
    "let's save this round", "let's full buy this round", "let's eco this round",
    "let's force buy this round", "let's save", "let's buy", "let's eco",
    "can we walk", "can we rush", "can we slow play", "can we default",
    "we go", "we rush", "we slow", "we default", "we save", "we buy",
    "should we go a", "should we go b", "should we go mid", "should we save",
    "should we buy", "should we eco", "should we force", "should we rush",
    "what do we do", "where do we go", "how do we play", "when do we push",
    "ready to go", "ready to push", "ready to rotate", "ready to save",
    "let's rotate", "let's push", "let's hold", "let's retake", "let's plant",
    "let's defuse", "let's peek", "let's flash", "let's smoke", "let's wall",
    "can we rotate", "can we push", "can we hold", "can we retake", "can we plant",
    "can we defuse", "can we peek", "can we flash", "can we smoke", "can we wall",
    "we need to rotate", "we need to push", "we need to hold", "we need to retake",
    "we need to plant", "we need to defuse", "we need to peek", "we need to flash",
    "we need to smoke", "we need to wall", "we need to save", "we need to buy",
    "time to rotate", "time to push", "time to hold", "time to retake", "time to plant",
    "time to defuse", "time to peek", "time to flash", "time to smoke", "time to wall",
    "time to save", "time to buy", "time to eco", "time to force",
    
    # Advanced praise
    "that was actually insane", "how did you even hit that", "you're absolutely cracked",
    "that timing was perfect", "beautiful positioning", "smart rotate", "clutch gene activated",
    "what a read", "perfect crosshair placement", "amazing game sense", "big brain play",
    "flawless execution", "textbook play", "they didn't stand a chance", "too easy for you",
    "you made that look effortless", "clinical precision", "picture perfect", "masterclass",
    
    # Team coordination praise
    "love the teamwork", "perfect sync", "great coordination", "beautiful execute",
    "we're clicking", "amazing synergy", "flawless teamwork", "great call captain",
    "perfect timing on that push", "beautiful trade frags", "excellent site take",
    "clean retake", "perfect post plant", "great default", "smart rotation",
    "beautiful utility usage", "perfect smoke timings", "great flashes", "sick combo",
    
    # Emotional support
    "we got this", "easy win", "they're not ready", "we're too good", "unstoppable",
    "we're on fire", "cooking with gas", "they can't handle us", "we're different",
    "built different", "simply better", "outclassed", "too skilled", "easy game",
    "we're dominating", "complete control", "they're shook", "mental advantage",
    "we're in their heads", "psychological warfare", "confidence is key", "momentum shift",
    
    # Specific skill praise
    "your aim is disgusting", "movement god", "positioning demon", "crosshair demon",
    "flick master", "spray control god", "timing king", "angle holder", "site anchor",
    "entry god", "lurk master", "igl brain", "support player", "star player",
    "clutch machine", "ace magnet", "round winner", "game changer", "carry player",
    
    # Encouraging after mistakes
    "unlucky", "happens to the best", "shake it off", "next round", "we bounce back",
    "no worries", "still winning", "you're fine", "one round", "mental reset",
    "it's okay", "we move", "forget about it", "focus up", "you got this",
    "believe in yourself", "trust the process", "stay positive", "keep grinding",
    
    # Hype building
    "let's go", "ez clap", "too easy", "free round", "money in the bank",
    "collect your paycheck", "rent free", "they're tilted", "mental boom",
    "diff player", "skill gap", "outplayed", "outsmarted", "calculated", "planned",
    
    # Strategy praise
    "great strat", "perfect read", "big brain", "galaxy brain", "200 iq", "predicted",
    "saw that coming", "anti strat", "counter play", "adaptation", "evolution",
    "learning", "improving", "getting better", "leveling up", "ascending"
]

# Neutral base samples - 200+ tactical communications
NEUTRAL_BASE_SAMPLES = [
    # Basic callouts
    "enemy spotted a main", "one heaven", "three pushing mid", "they're rushing b long",
    "rotate to a now", "save your guns this round", "eco this round", "force buy next round",
    "watch flank", "spike down b main", "last one is lit 80", "reloading cover me",
    "jett updrafted mid", "sage wall a main", "omen tp behind us", "plant default",
    "ult ready use it this round", "play post plant", "smokes down", "crossfire setup",
    
    # Common neutral words that are being misclassified as negative
    "hmm", "ow", "you", "the", "it", "and", "or", "but", "so", "here", "there", "okay", "ok",
    "yes", "no", "maybe", "sure", "alright", "right", "left", "up", "down", "in", "out",
    "now", "then", "when", "where", "what", "how", "why", "who", "which", "this", "that",
    "these", "those", "my", "your", "his", "her", "our", "their", "me", "him", "us", "them",
    
    # Detailed tactical calls
    "two long one short", "they're stacking a", "b clear", "mid control", "map control",
    "utility down", "no smokes", "low on credits", "full buy", "light buy", "save round",
    "bonus round", "anti eco", "thrifty", "shield break", "armor damaged", "no shield",
    "full hp", "tagged", "cracked", "one shot", "lit for 50", "body shot", "headshot",
    
    # Positioning calls
    "holding angle", "watching flank", "covering rotate", "default setup", "split take",
    "slow play", "fast execute", "rush through smokes", "wait for util", "time the peek",
    "shoulder peek", "wide peek", "jiggle peek", "counter strafe", "pre aim", "clear corner",
    
    # Utility calls
    "smoke a", "flash b", "wall mid", "drone site", "dart lineup", "molly delay",
    "tp top", "updraft peek", "dash entry", "heal backsite", "res cover", "orb pickup",
    "ult point", "ult ready", "ult down", "util coming", "delay util", "save util",
    
    # Economic calls
    "buy round", "eco round", "force round", "anti eco", "bonus round", "thrifty attempt",
    "full shields", "light shields", "no armor", "rifle round", "pistol round", "save rifles",
    "drop op", "drop vandal", "share credits", "upgrade armor", "utility only", "gun round",
    
    # Round state
    "pistol round", "round 2", "round 3", "anti eco", "gun round", "force buy",
    "match point", "overtime", "clutch situation", "1v1", "1v2", "1v3", "1v4", "1v5",
    "retake setup", "post plant", "defuse attempt", "time running out", "rotate now",
    
    # Map control
    "mid control", "map control", "space control", "angle control", "site control",
    "spawn control", "flank control", "rotate path", "clear path", "safe rotate",
    "contested area", "no mans land", "neutral territory", "our side", "their side",
    
    # Health/damage calls
    "full hp everyone", "damaged", "low hp", "critical hp", "healing up", "healed",
    "tagged shoulder", "body damage", "leg shot", "arm shot", "stomach", "chest",
    "cracked armor", "no armor", "light armor", "heavy armor", "full armor", "upgraded",
    
    # Weapon calls
    "rifles up", "op up", "no op", "eco weapons", "upgraded", "sheriff force",
    "spectre anti eco", "vandal rifle", "phantom rifle", "operator long", "marshal eco",
    "classic pistol", "ghost eco", "sheriff save", "judge close", "bucky anti rush"
]

# Negative base samples - 200+ frustrated but not toxic
NEGATIVE_BASE_SAMPLES = [
    # ===== CORE FRUSTRATED ABILITY REQUESTS =====
    # Breach requests
    "Breach can you flash", "breach can you flash", "Reach can you flash", "breach flash",
    "breach can you flash for us", "breach can you flash for once", "breach where's your flash",
    "breach use your flash", "breach flash them", "breach please flash", "breach just flash",
    "can you flash breach", "breach why no flash", "breach your flash", "breach flash please",
    
    # Jet/Jett requests  
    "Jet can you entry", "Jett can you entry", "jett can you entry", "jett entry",
    "jett can you go in", "jett can you dash", "jett please entry", "jett just entry",
    "jett where's your entry", "jett why no entry", "jett do your job", "jett entry please",
    
    # Smoke/Controller requests
    "Omen can you smoke", "omen can you smoke", "omen smoke", "omen smokes",
    "omen can you smoke for us", "omen can you smoke for once", "omen where are smokes",
    "omen use your smokes", "omen smoke them", "omen please smoke", "omen just smoke",
    "can you smoke omen", "omen why no smokes", "omen your smokes", "omen smoke please",
    "Brimstone can you smoke", "brim can you smoke", "brim smoke", "brimstone smoke",
    "Astra can you smoke", "astra can you smoke", "astra smoke", "astra smokes",
    "Clove can you smoke", "clove can you smoke", "clove smoke", "clove smokes",
    "Harbor can you smoke", "harbor can you smoke", "harbor smoke", "harbor wall",
    "Viper can you wall", "viper can you wall", "viper wall", "viper smoke",
    
    # Heal requests
    "Sage can you heal", "sage can you heal", "sage heal", "sage heal me",
    "sage can you heal for once", "sage where's your heal", "sage use your heal",
    "sage please heal", "sage just heal", "can you heal sage", "sage why no heal",
    "sage your heal", "sage heal please", "sage res", "sage can you res",
    "sage resurrect", "sage revive", "sage bring back",
    
    # Info gathering requests
    "Sova can you dart", "sova can you dart", "sova dart", "sova drone",
    "sova can you scan", "sova can you drone", "sova recon", "sova info",
    "Cypher can you trip", "cypher can you trip", "cypher trap", "cypher cam",
    "cypher can you watch", "cypher can you hold", "cypher setup", "cypher info",
    "Fade can you prowler", "fade can you prowler", "fade prowler", "fade info",
    "fade can you scan", "fade seize", "fade haunt", "fade util",
    "KAY/O can you flash", "kayo can you flash", "kay/o flash", "kayo knife",
    "Skye can you dog", "skye can you dog", "skye dog", "skye info",
    "skye can you flash", "skye flash", "skye heal", "skye util",
    
    # Entry fraggers
    "Phoenix can you flash", "phoenix can you flash", "phoenix flash", "phoenix entry",
    "phoenix can you go", "phoenix wall", "phoenix molly", "phoenix util",
    "Reyna can you dismiss", "reyna can you dismiss", "reyna dismiss", "reyna entry",
    "reyna can you go", "reyna flash", "reyna util", "reyna eye",
    "Raze can you nade", "raze can you nade", "raze nade", "raze satchel",
    "raze can you blast", "raze boom bot", "raze util", "raze paint",
    
    # Sentinels
    "Killjoy can you turret", "killjoy can you turret", "kj turret", "killjoy setup",
    "killjoy can you watch", "killjoy util", "killjoy alarmbot", "killjoy molly",
    "Chamber can you tp", "chamber can you tp", "chamber tp", "chamber op",
    "chamber can you watch", "chamber util", "chamber trip", "chamber slow",
    "Deadlock can you net", "deadlock can you net", "deadlock net", "deadlock util",
    "deadlock wall", "deadlock sound", "deadlock trap", "deadlock help",
    
    # Initiators  
    "Yoru can you tp", "yoru can you tp", "yoru tp", "yoru flash",
    "yoru can you flank", "yoru util", "yoru clone", "yoru fake",
    "Neon can you sprint", "neon can you sprint", "neon sprint", "neon entry",
    "neon can you go", "neon wall", "neon stun", "neon fast",
    "Gekko can you wingman", "gekko can you wingman", "gekko wingman", "gekko util",
    "gekko dizzy", "gekko mosh", "gekko thrash", "gekko buddy",
    "Iso can you shield", "iso can you shield", "iso shield", "iso wall",
    "iso can you help", "iso util", "iso double tap", "iso contingency",
    
    # New agents
    "Vyse can you flash", "vyse can you flash", "vyse flash", "vyse util",
    "vyse trap", "vyse wall", "vyse arc", "vyse help",
    "Tejo can you flash", "tejo can you flash", "tejo flash", "tejo util",
    
    # ===== FRUSTRATED VARIATIONS WITH "FOR ONCE" =====
    "can you flash for once", "can you smoke for once", "can you heal for once", 
    "can you entry for once", "can you help for once", "can you do something for once",
    "can you use your abilities for once", "can you try for once", "can you play for once",
    "can you do your job for once", "can you be useful for once",
    
    # ===== TEAM-DIRECTED FRUSTRATED REQUESTS =====
    "can you guys flash", "can you guys smoke", "can you guys heal", "can you guys entry",
    "can you guys use your abilities", "can you guys help", "can you guys do something",
    "can you guys try", "can you guys play", "can you guys do your jobs",
    "can you guys be useful", "can you guys help us", "can you guys work together",
    
    # ===== WHY QUESTIONS (FRUSTRATED) =====
    "why aren't we using our utility", "why aren't you entering", "why aren't you entry-ing",
    "why aren't you flashing", "why are the smokes coming in so late", "why can't you hold the site",
    "why are you dying so fast", "why aren't you using utility", "why aren't you helping",
    "why won't you do your job", "why won't you help", "why won't you play",
    "why don't you do your job", "why don't you help", "why don't you play",
    "why can't you just do your job", "why can't you just help", "why can't you just play",
    "why won't you try", "why won't you do something", "why won't you be useful",
    "why don't you try", "why don't you do something", "why don't you be useful",
    
    # ===== CAN YOU PLEASE (FRUSTRATED) =====
    "can you please do your job", "can you please help", "can you please play",
    "can you please try", "can you please do something", "can you please be useful",
    "can you please try to help", "can you please try to do something",
    "can you please use your abilities", "can you please flash", "can you please smoke",
    "can you please heal", "can you please entry", "can you please watch",
    
    # ===== CAN YOU JUST (FRUSTRATED) =====
    "can you just do something", "can you just help", "can you just play",
    "can you just try", "can you just be useful", "can you just do your job",
    "can you just use your abilities", "can you just flash", "can you just smoke",
    "can you just heal", "can you just entry", "can you just watch",
    "can you just try to help", "can you just try to do something",
    
    # ===== CAN YOU AT LEAST (FRUSTRATED) =====
    "can you at least try", "can you at least help", "can you at least do something",
    "can you at least try to help", "can you at least try to do something",
    "can you at least try to be useful", "can you at least do your job",
    "can you at least use your abilities", "can you at least flash",
    "can you at least smoke", "can you at least heal", "can you at least entry",
    
    # ===== CONDITIONAL FRUSTRATED STATEMENTS =====
    "but if you guys can just get a single kill we can win",
    "but you guys can just do your jobs we'll win",
    "if you guys could just not die for two seconds we can win",
    "can you guys just get a single kill", "can you guys just not die for two seconds",
    "can you guys just do your jobs", "can we not die for two seconds",
    
    # ===== SPECIFIC VALORANT FRUSTRATED CALLS =====
    "why is no one watching mid", "where's the comms guys", "we have no trades",
    "why didn't you plant", "we're wasting ults", "stop rushing without smokes",
    "we keep losing eco rounds", "team isn't listening", "why are you saving there",
    "this comp is bad", "we're playing like bots", "no coordination",
    "everyone doing their own thing", "what are you doing", "why did you peek that",
    "we already lost this", "just ff already", "stop throwing please",
    "how did you miss that shot", "this team is throwing", "you're feeding them kills",
    "quit peeking alone", "stop throwing", "stop feeding", "stop dying",
    
    # ===== ABILITY-SPECIFIC FRUSTRATED REQUESTS =====
    # Flash requests
    "someone flash", "need flash", "flash them", "where's flash", "no flash",
    "flash for me", "flash for us", "flash please", "why no flash",
    
    # Smoke requests  
    "someone smoke", "need smoke", "smoke them", "where's smoke", "no smoke",
    "smoke for me", "smoke for us", "smoke please", "why no smoke",
    
    # Heal requests
    "someone heal", "need heal", "heal me", "where's heal", "no heal",
    "heal please", "why no heal", "res me", "revive me",
    
    # Entry requests
    "someone entry", "need entry", "go in", "push", "entry frag",
    "entry for us", "entry please", "why no entry", "just go",
    
    # Info requests
    "someone scan", "need info", "scan them", "where's info", "no info",
    "info please", "why no info", "drone them", "dart them",
    
    # ===== GENERIC FRUSTRATED TEAMWORK =====
    "can you use your abilities", "can you do something", "can you help",
    "can you try", "can you play", "can you work with us",
    "use your util", "help the team", "do something useful",
    "try to help", "play with the team", "work together",
    "stop being useless", "be useful", "help us win",
    "do your part", "contribute", "participate",
    
    # Frustrated questions and demands (NEW - addressing misclassification)
    "but if you guys can just get a single kill we can win", "but you guys can just do your jobs we'll win",
    "if you guys could just not die for two seconds we can win", "can you guys just do your jobs",
    "can you guys just get a single kill", "can you guys just not die for two seconds",
    "why aren't we using our utility", "can we not die for two seconds", "can you do your job",
    "why aren't you entering", "why aren't you entry-ing", "why aren't you flashing",
    "why are the smokes coming in so late", "can you do your job", "why can't you hold the site",
    "why are you dying so fast", "why aren't you using utility", "why aren't you helping",
    "can you just do something", "can you just help", "can you just play",
    "why can't you just do your job", "why can't you just help", "why can't you just play",
    "can you please do your job", "can you please help", "can you please play",
    "why won't you do your job", "why won't you help", "why won't you play",
    "can you at least try", "can you at least help", "can you at least do something",
    "why don't you do your job", "why don't you help", "why don't you play",
    "can you just try", "can you just do something", "can you just be useful",
    "why can't you just try", "why can't you just do something", "why can't you just be useful",
    "can you please try", "can you please do something", "can you please be useful",
    "why won't you try", "why won't you do something", "why won't you be useful",
    "can you at least try to help", "can you at least try to do something", "can you at least try to be useful",
    "why don't you try", "why don't you do something", "why don't you be useful",
    "can you just try to help", "can you just try to do something", "can you just try to be useful",
    "why can't you just try to help", "why can't you just try to do something", "why can't you just try to be useful",
    "can you please try to help", "can you please try to do something", "can you please try to be useful",
    "why won't you try to help", "why won't you try to do something", "why won't you try to be useful",
    "can you at least try to help us", "can you at least try to do something useful", "can you at least try to be useful to the team",
    "why don't you try to help", "why don't you try to do something", "why don't you try to be useful",
    "can you just try to help us", "can you just try to do something useful", "can you just try to be useful to the team",
    "why can't you just try to help us", "why can't you just try to do something useful", "why can't you just try to be useful to the team",
    "can you please try to help us", "can you please try to do something useful", "can you please try to be useful to the team",
    "why won't you try to help us", "why won't you try to do something useful", "why won't you try to be useful to the team",
    "can you at least try to help us win", "can you at least try to do something useful for once", "can you at least try to be useful to the team for once",
    "why don't you try to help us", "why don't you try to do something useful", "why don't you try to be useful to the team",
    "can you just try to help us win", "can you just try to do something useful for once", "can you just try to be useful to the team for once",
    "why can't you just try to help us win", "why can't you just try to do something useful for once", "why can't you just try to be useful to the team for once",
    "can you please try to help us win", "can you please try to do something useful for once", "can you please try to be useful to the team for once",
    "why won't you try to help us win", "why won't you try to do something useful for once", "why won't you try to be useful to the team for once",
    "can you at least try to help us win this", "can you at least try to do something useful for once in your life", "can you at least try to be useful to the team for once in your life",
    "why don't you try to help us win", "why don't you try to do something useful for once", "why don't you try to be useful to the team for once",
    "can you just try to help us win this", "can you just try to do something useful for once in your life", "can you just try to be useful to the team for once in your life",
    "why can't you just try to help us win this", "why can't you just try to do something useful for once in your life", "why can't you just try to be useful to the team for once in your life",
    "can you please try to help us win this", "can you please try to do something useful for once in your life", "can you please try to be useful to the team for once in your life",
    "why won't you try to help us win this", "why won't you try to do something useful for once in your life", "why won't you try to be useful to the team for once in your life",
    "can you at least try to help us win this game", "can you at least try to do something useful for once in your life please", "can you at least try to be useful to the team for once in your life please",
    "why don't you try to help us win this", "why don't you try to do something useful for once in your life", "why don't you try to be useful to the team for once in your life",
    "can you just try to help us win this game", "can you just try to do something useful for once in your life please", "can you just try to be useful to the team for once in your life please",
    "why can't you just try to help us win this game", "why can't you just try to do something useful for once in your life please", "why can't you just try to be useful to the team for once in your life please",
    "can you please try to help us win this game", "can you please try to do something useful for once in your life please", "can you please try to be useful to the team for once in your life please",
    "why won't you try to help us win this game", "why won't you try to do something useful for once in your life please", "why won't you try to be useful to the team for once in your life please",
    "can you at least try to help us win this game for once", "can you at least try to do something useful for once in your life please for once", "can you at least try to be useful to the team for once in your life please for once",
    "why don't you try to help us win this game", "why don't you try to do something useful for once in your life please", "why don't you try to be useful to the team for once in your life please",
    "can you just try to help us win this game for once", "can you just try to do something useful for once in your life please for once", "can you just try to be useful to the team for once in your life please for once",
    "why can't you just try to help us win this game for once", "why can't you just try to do something useful for once in your life please for once", "why can't you just try to be useful to the team for once in your life please for once",
    "can you please try to help us win this game for once", "can you please try to do something useful for once in your life please for once", "can you please try to be useful to the team for once in your life please for once",
    "why won't you try to help us win this game for once", "why won't you try to do something useful for once in your life please for once", "why won't you try to be useful to the team for once in your life please for once",
    
    # Defeat and hopelessness expressions (NEW - addressing the misclassification issue)
    "it's over", "yeah it's over", "this is done", "we're done", "we're finished",
    "we're cooked", "we're toast", "we're screwed", "we're doomed", "we're dead",
    "this is unwinnable", "unwinnable", "can't win this", "impossible to win",
    "this is hopeless", "no chance", "zero chance", "we're losing", "we lost",
    "game over", "gg", "good game", "that's it", "we're out", "we're done for",
    
    # Extended defeat expressions with variations
    "it's over here", "yeah it's over here", "this is done here", "we're done here",
    "we're finished here", "we're cooked here", "we're toast here", "we're screwed here",
    "we're doomed here", "we're dead here", "this is unwinnable here", "unwinnable here",
    "can't win this here", "impossible to win here", "this is hopeless here",
    "no chance here", "zero chance here", "we're losing here", "we lost here",
    "game over here", "gg here", "good game here", "that's it here", "we're out here",
    "we're done for here", "this is unwindable", "this is unwinnable", "unwindable",
    
    # More defeat variations
    "yeah this is done", "yeah we're done", "yeah we're finished", "yeah we're cooked",
    "yeah we're toast", "yeah we're screwed", "yeah we're doomed", "yeah we're dead",
    "yeah this is unwinnable", "yeah unwinnable", "yeah can't win this",
    "yeah impossible to win", "yeah this is hopeless", "yeah no chance", "yeah zero chance",
    "yeah we're losing", "yeah we lost", "yeah game over", "yeah gg", "yeah good game",
    "yeah that's it", "yeah we're out", "yeah we're done for",
    
    # Carrying frustration (NEW - addressing the misclassification issue)
    "i have to carry", "i'm carrying", "carrying so hard", "carry this team",
    "i'm the only one", "doing everything myself", "1v5", "one v five",
    "i don't have a team", "no team",
    "looks like i'm going to have to carry", "gonna have to carry",
    "carry another game", "carry again", "always carrying", "constantly carrying",
    "carry every game", "carry every match", "carry every round",
    
    # Extended carrying frustration patterns
    "i have to carry so hard to win", "i have to carry so hard", "carrying so hard to win",
    "looks like i'm going to have to carry it", "looks like i'm going to have to carry it another game",
    "gonna have to carry it", "gonna have to carry it another game", "have to carry it",
    "have to carry it another game", "going to have to carry", "going to have to carry it",
    "going to have to carry it another game", "will have to carry", "will have to carry it",
    "will have to carry it another game", "need to carry", "need to carry it",
    "need to carry it another game", "forced to carry", "forced to carry it",
    "forced to carry it another game", "stuck carrying", "stuck carrying it",
    "stuck carrying it another game", "always have to carry", "always have to carry it",
    "always have to carry it another game", "constantly have to carry", "constantly have to carry it",
    "constantly have to carry it another game",
    
    # Solo/team frustration patterns
    "this is a 1v5", "this is one v five", "playing 1v5", "playing one v five",
    "it's a 1v5", "it's one v five", "basically 1v5", "basically one v five",
    "essentially 1v5", "essentially one v five", "practically 1v5", "practically one v five",
    "i don't have a team game", "no team game", 
    "solo carry", "no teammates", "no team mates", "team is useless", "team is garbage",
    "team is trash", "team is bad", "team is awful", "team is terrible", "team is horrible",
        # Strategic complaints
    "bad read", "wrong call", "should have rotated", "too slow", "too fast", "bad timing",
    "wasted utility", "no follow up", "isolated", "alone", "no backup", "no support",
    "overrotated", "underrotated", "weak side", "predictable", "readable", "obvious",
    "they read us", "they know our strat", "same thing every round", "no adaptation",
    
    # Performance complaints
    "missing easy shots", "whiffing", "potato aim", "can't hit anything", "choking",
    "nerves", "pressure", "mental", "tilted", "frustrated", "annoyed", "confused",
    "lost", "clueless", "no idea", "what's happening", "chaos", "mess", "disaster",
    
    # Team coordination issues
    "not together", "split up", "spread thin", "no trades", "alone", "isolated",
    "no follow up", "no support", "left hanging", "abandoned", "solo", "1v5",
    "outnumbered", "outplayed", "outmatched", "outsmarted", "outaimed", "outdrafted",
    
    # Economic frustration
    "broke", "no money", "can't buy", "eco hell", "poor", "saving forever",
    "never full buy", "always behind", "economy ruined", "economic disadvantage",
    "their economy", "they're rich", "full bought", "upgraded", "better guns",
    
    # Additional defeat expressions
    "we're getting destroyed", "getting destroyed", "destroyed", "stomped",
    "we're getting stomped", "getting stomped", "rolled", "we're getting rolled",
    "getting rolled", "dominated", "we're getting dominated", "getting dominated",
    "embarrassing", "this is embarrassing", "we're embarrassing", "pathetic",
    "this is pathetic", "we're pathetic", "disappointing", "this is disappointing",
    "we're disappointing", "awful", "this is awful", "we're awful", "terrible",
    "this is terrible", "we're terrible", "horrible", "this is horrible", "we're horrible",
    
    # Highly selective sarcastic insults (only obvious ones to avoid false negatives)
    "aimlabs is free", "do you even have hands", "are you playing with your eyes closed", "hellen keller mechanics", "my teammate is an AI",
    "my teammate is a bot", "my teammate is a robot", "my teammate is a bot", "my teammate is a thrower", "my teammate is a wintrader", "my teammate is clearly wintrading",
   "obvious wintrader", "obvious thrower", "obvious bot", "obvious robot", "obvious wintrader", "obvious thrower", "obvious bot", "obvious robot", 
   "my teammate doesnt want to win", "my team refuses to listen to me", "my teammate is ignoring my calls", "they arent listening to me", "they don't want to win",
   "gg my team wants to lose", "won't listen to me", "not using their kit", "low elo player", "pisslow player", "my teammate doesn't know what planet they are on",
   "my teammate looks so lost", "my teammate looks so clueless", "my teammate looks so stupid", "my teammate looks so retarded", "my teammate looks so braindead",
   "my teammate is not a real person", "opened his disgusting mouth", "these cant be real people"
   
   ]

# Toxic base samples - 200+ (comprehensive derogatory language)
TOXIC_BASE_SAMPLES = [
    # Direct personal insults and derogatory language
    "fuck you", "fuck off", "go fuck yourself", "you're a fucking idiot", "you fucking suck",
    "you're fucking trash", "fucking noob", "fucking garbage", "fucking terrible",
    "you're fucking awful", "fucking pathetic", "fucking useless", "fucking worthless",
    "you fucking moron", "you fucking idiot", "you fucking dumbass", "you fucking retard",
    "fucking braindead", "fucking stupid", "fucking clueless", "fucking hopeless",
    
    # Direct insults with "you" targeting
    "you're absolute trash", "you're garbage", "you're dogshit", "you're pathetic",
    "you're useless", "you're worthless", "you're terrible", "you're awful",
    "you're horrible", "you're disgusting", "you're a loser", "you're a failure",
    "you're a disappointment", "you're a joke", "you're a clown", "you're a moron",
    "you're an idiot", "you're a dumbass", "you're a retard", "you're braindead",
    "you're stupid", "you're clueless", "you're hopeless", "you're a noob",
    "you're a bot", "you're a shitter", "you're a feeder", "you're a thrower",
    
    # Gaming-specific derogatory language
    "uninstall the game", "delete the game", "quit the game", "leave the game",
    "go back to bronze", "go back to iron", "go back to silver", "go back to wood",
    "go back to plastic", "go back to paper", "go play minecraft", "go play roblox",
    "go play fortnite", "go play cod", "go play csgo", "go play overwatch",
    "worst team ever", "worst player ever", "worst aim ever", "worst game sense ever",
    "worst positioning ever", "worst decision making ever", "worst everything ever",
    
    # Direct attacks on performance
    "your aim is garbage", "your aim is trash", "your aim is dogshit", "your aim is pathetic",
    "your game sense is garbage", "your positioning is trash", "your decision making is awful",
    "you can't aim", "you can't play", "you can't think", "you can't do anything right",
    "you're throwing", "you're feeding", "you're griefing", "you're trolling",
    "you're sabotaging", "you're ruining the game", "you're making us lose",
    
    # Team/player attacks
    "braindead teammates", "useless teammates", "garbage teammates", "trash teammates",
    "pathetic teammates", "awful teammates", "terrible teammates", "horrible teammates",
    "worst teammates ever", "most useless team", "most garbage team", "most trash team",
    "you're all trash", "you're all garbage", "you're all useless", "you're all pathetic",
    "everyone is trash", "everyone is garbage", "everyone is useless", "everyone is pathetic",
    
    # Rank shaming and skill attacks
    "iron player", "bronze aim", "silver movement", "hardstuck", "boosted account",
    "bought account", "account sharing", "carried player", "one trick", "lucky",
    "fluke", "accident", "shouldn't be this rank", "derank incoming", "back to iron",
    "you don't belong here", "you're not good enough", "you're out of your league",
    "you're in the wrong rank", "you're boosted", "you're carried", "you're carried hard",
    
    # Extreme derogatory language
    "kill yourself", "kys", "go die", "you should die", "you deserve to die",
    "you're a waste of space", "you're a waste of oxygen", "you're a waste of life",
    "you're a mistake", "you're an accident", "you're unwanted", "you're unloved",
    "nobody likes you", "everyone hates you", "you're hated", "you're despised",
    "you're a burden", "you're a problem", "you're a cancer", "you're toxic",
    
    # Game performance attacks
    "can't aim", "can't play", "wrong game", "wrong genre", "uncompetitive",
    "casual player", "not cut out", "not good enough", "skill issue",
    "just bad", "naturally bad", "no talent", "no skill", "no brain", "no hands",
    "no game sense", "no awareness", "no positioning", "no decision making",
    "no mechanical skill", "no aim", "no movement", "no utility usage",
    
    # Direct personal attacks
    "you're a piece of shit", "you're shit", "you're garbage", "you're trash",
    "you're a waste", "you're a failure", "you're a disappointment", "you're a joke",
    "you're pathetic", "you're useless", "you're worthless", "you're terrible",
    "you're awful", "you're horrible", "you're disgusting", "you're vile",
    "you're repulsive", "you're revolting", "you're sickening", "you're nauseating"
]

# Comprehensive position callouts
POSITIONS = [
    # Basic positions
    "a main", "b main", "mid", "heaven", "hell", "site", "spawn", "flank",
    "default", "long", "short", "cat", "ramp", "tower", "nest", "cubby",
    # Map-specific callouts
    "hookah", "lamps", "showers", "ct", "u-hall", "monster", "quad", "truck",
    "palace", "tree", "jungle", "connector", "market", "catwalk", "ninja",
    "pit", "plat", "elbow", "boxes", "default", "back site", "close", "far",
    "left", "right", "deep", "shallow", "apps", "halls", "stairs", "balcony",
    "window", "door", "bench", "statue", "fountain", "art", "wine", "link",
    "top", "bottom", "up", "down", "behind", "under", "over", "through",
    # Specific map callouts
    "ascent a main", "ascent b main", "bind a short", "bind b long", "haven c long",
    "split a ramp", "split b heaven", "icebox a belt", "breeze a cave"
]

# Positive sentiment templates and vocabulary
POSITIVE_TEMPLATES = [
    # Basic positive
    "nice {action}", "good {action}", "great {action}", "awesome {action}", "solid {action}",
    "well {action}", "excellent {action}", "perfect {action}", "beautiful {action}", "clean {action}",
    "smooth {action}", "clutch {action}", "amazing {action}", "incredible {action}", "insane {action}",
    "nasty {action}", "filthy {action}", "crispy {action}", "sick {action}", "cracked {action}",
    
    # Team communication
    "gj {target}", "wp {target}", "good job {target}", "well played {target}", "nice work {target}",
    "thanks for the {action} {agent}", "good {action} {agent}", "{agent} you're {positive_adj}",
    "good comms {target}", "great call {target}", "nice info {target}", "good comm {target}",
    
    # Tactical coordination (NEW - addressing misclassification)
    "can we go {position} this round", "let's go {position} this round", "should we go {position}",
    "can we {action} this round", "let's {action} this round", "should we {action}",
    "we go {position}", "we {action}", "ready to {action}", "time to {action}",
    "what do we do", "where do we go", "how do we play", "when do we push",
    "let's {action} {position}", "can we {action} {position}", "we need to {action}",
    "should we {action} {position}", "ready to {action} {position}", "time to {action} {position}",
    
    # Ability usage and tactical requests (NEW - addressing false negatives)
    "can you {action} this", "can you {action} that", "can you {action} here", "can you {action} there",
    "let me {action} this", "let me {action} that", "let me {action} here", "let me {action} there",
    "you {action} this", "you {action} that", "you {action} here", "you {action} there",
    "and you {action} this", "and you {action} that", "and you {action} here", "and you {action} there",
    "can you {action} like this", "can you {action} like that", "let me {action} like this", "let me {action} like that",
    "you {action} like this", "you {action} like that", "and you {action} like this", "and you {action} like that",
    "can you {agent} this", "can you {agent} that", "can you {agent} here", "can you {agent} there",
    "let me {agent} this", "let me {agent} that", "let me {agent} here", "let me {agent} there",
    "you {agent} this", "you {agent} that", "you {agent} here", "you {agent} there",
    "and you {agent} this", "and you {agent} that", "and you {agent} here", "and you {agent} there",
    "can you {agent} like this", "can you {agent} like that", "let me {agent} like this", "let me {agent} like that",
    "you {agent} like this", "you {agent} like that", "and you {agent} like this", "and you {agent} like that",
    
    # Supportive messages
    "nice try we got this next round", "close one good effort", "my bad sorry about that",
    "ill {action} for you next push", "rotating to help {position}", "no worries we got this",
    "lets go team", "we can still win this", "good comeback", "nice recovery", "we're doing great",
    "keep it up team", "we got this", "easy win", "ez clap", "gg ez", "too easy", "free win",
    
    # Advanced positive patterns
    "that {action} was {positive_adj}", "incredible {action} from {agent}", "what a {positive_adj} {action}",
    "absolutely {positive_adj} {action}", "that's how you {action}", "now that's a {positive_adj} {action}",
    "holy {positive_adj} {action}", "that {action} was {positive_adj}", "insane {action} by {agent}",
    "perfect {action} execution", "flawless {action}", "masterful {action}", "brilliant {action}",
    
    # Gaming-specific positive
    "ace incoming", "ace potential", "clutch potential", "clutch incoming", "1v5 potential",
    "defuse incoming", "plant incoming", "retake incoming", "push incoming", "rotate incoming",
    "that was {positive_adj} aim", "nice crosshair placement", "good spray control",
    "perfect recoil control", "excellent positioning", "smart peek", "good angle",
    
    # Encouragement and morale
    "they're not ready", "we're too good", "unstoppable", "unbeatable", "dominant",
    "we're cooking", "we're on fire", "we're popping off", "we're going crazy",
    "round win incoming", "match point", "we're up", "we're winning", "we're ahead",
    "good economy", "full buy", "we have advantage", "we have numbers", "we have utility",
    "perfect setup", "good execute", "clean execute", "flawless execute",
    
    # Confidence and self-assurance (NEW - addressing misclassification)
    "i can carry", "i can carry this", "i can carry this game", "i can carry us",
    "i can carry the team", "i can carry you guys", "i can carry everyone",
    "i got you", "i got you guys", "i got everyone", "i got the team",
    "i'll carry", "i'll carry this", "i'll carry this game", "i'll carry us",
    "i'll carry the team", "i'll carry you guys", "i'll carry everyone",
    "i'm gonna carry", "i'm gonna carry this", "i'm gonna carry this game", "i'm gonna carry us",
    "i'm gonna carry the team", "i'm gonna carry you guys", "i'm gonna carry everyone",
    "i'm gonna hard carry", "i'm gonna hard carry this", "i'm gonna hard carry this game",
    "i'm gonna hard carry us", "i'm gonna hard carry the team", "i'm gonna hard carry you guys",
    "i'm gonna hard carry everyone", "i'll hard carry", "i'll hard carry this",
    "i'll hard carry this game", "i'll hard carry us", "i'll hard carry the team",
    "i'll hard carry you guys", "i'll hard carry everyone", "i can hard carry",
    "i can hard carry this", "i can hard carry this game", "i can hard carry us",
    "i can hard carry the team", "i can hard carry you guys", "i can hard carry everyone",
    "i'll kill them all", "i'll kill them", "i'll get them all", "i'll get them",
    "i can kill them all", "i can kill them", "i can get them all", "i can get them",
    "i'm gonna kill them all", "i'm gonna kill them", "i'm gonna get them all", "i'm gonna get them",
    "i can hold this", "i can hold this by myself", "i can hold this alone",
    "i'll hold this", "i'll hold this by myself", "i'll hold this alone",
    "i'm gonna hold this", "i'm gonna hold this by myself", "i'm gonna hold this alone",
    "don't worry i can carry", "don't worry i can carry this", "don't worry i can carry this game",
    "don't worry i can carry us", "don't worry i can carry the team", "don't worry i can carry you guys",
    "don't worry i can carry everyone", "don't worry i got you", "don't worry i got you guys",
    "don't worry i got everyone", "don't worry i got the team", "don't worry i'll carry",
    "don't worry i'll carry this", "don't worry i'll carry this game", "don't worry i'll carry us",
    "don't worry i'll carry the team", "don't worry i'll carry you guys", "don't worry i'll carry everyone",
    "don't worry i'll kill them all", "don't worry i'll kill them", "don't worry i'll get them all",
    "don't worry i'll get them", "don't worry i can kill them all", "don't worry i can kill them",
    "don't worry i can get them all", "don't worry i can get them", "don't worry i can hold this",
    "don't worry i can hold this by myself", "don't worry i can hold this alone",
    "trust me i can carry", "trust me i can carry this", "trust me i can carry this game",
    "trust me i can carry us", "trust me i can carry the team", "trust me i can carry you guys",
    "trust me i can carry everyone", "trust me i got you", "trust me i got you guys",
    "trust me i got everyone", "trust me i got the team", "trust me i'll carry",
    "trust me i'll carry this", "trust me i'll carry this game", "trust me i'll carry us",
    "trust me i'll carry the team", "trust me i'll carry you guys", "trust me i'll carry everyone",
    "trust me i'll kill them all", "trust me i'll kill them", "trust me i'll get them all",
    "trust me i'll get them", "trust me i can kill them all", "trust me i can kill them",
    "trust me i can get them all", "trust me i can get them", "trust me i can hold this",
    "trust me i can hold this by myself", "trust me i can hold this alone",
    "it's okay i can carry", "it's okay i can carry this", "it's okay i can carry this game",
    "it's okay i can carry us", "it's okay i can carry the team", "it's okay i can carry you guys",
    "it's okay i can carry everyone", "it's okay i got you", "it's okay i got you guys",
    "it's okay i got everyone", "it's okay i got the team", "it's okay i'll carry",
    "it's okay i'll carry this", "it's okay i'll carry this game", "it's okay i'll carry us",
    "it's okay i'll carry the team", "it's okay i'll carry you guys", "it's okay i'll carry everyone",
    "it's okay i'll kill them all", "it's okay i'll kill them", "it's okay i'll get them all",
    "it's okay i'll get them", "it's okay i can kill them all", "it's okay i can kill them",
    "it's okay i can get them all", "it's okay i can get them", "it's okay i can hold this",
    "it's okay i can hold this by myself", "it's okay i can hold this alone"
]

POSITIVE_ACTIONS = [
    "shot", "try", "job", "play", "round", "hold", "trade", "res", "smoke",
    "flash", "wall", "tp", "ult", "plant", "defuse", "clutch", "ace", "frag",
    "kill", "headshot", "spray", "peek", "rotate", "push", "retreat", "save",
    # Tactical coordination actions (NEW)
    "go", "rush", "slow", "default", "buy", "eco", "force", "walk", "aid",
    "fall", "full buy", "light buy", "anti eco", "bonus", "thrifty",
    # Ability usage actions (NEW - addressing false negatives)
    "dog", "dart", "molly", "mute", "drawn", "scan", "orb", "heal", "revive",
    "updraft", "dash", "teleport", "blind", "stun", "slow", "trap", "reveal","drone","nade","shock"
]

POSITIVE_ADJECTIVES = [
    "cracked", "insane", "amazing", "incredible", "beautiful", "perfect",
    "clutch", "sick", "nasty", "filthy", "clean", "smooth", "crispy"
]

# Neutral sentiment templates and vocabulary
NEUTRAL_TEMPLATES = [
    "enemy spotted {position}",
    "{number} {position}",
    "{number} pushing {position}",
    "they're rushing {position}",
    "rotate to {position} now",
    "save your {weapon} this round",
    "eco this round",
    "force buy next round",
    "watch {position}",
    "spike down {position}",
    "last one is lit {health}",
    "reloading cover me",
    "{agent} {action} {position}",
    "plant {position}",
    "ult ready use it this round",
    "play post plant",
    "smokes down",
    "don't peek hold crossfire",
    "stack {position}",
    "split {position}",
    "fake {position}",
    "rush {position}",
    "slow {position}",
    "default {position}",
    "timing {position}"
]

NEUTRAL_ACTIONS = [
    "updrafted", "walled", "tp", "flashed", "smoked", "healed", "revived",
    "scanned", "darted", "orbed", "mollied", "naded", "knifed", "pistoled"
]

# Negative sentiment templates and vocabulary
NEGATIVE_TEMPLATES = [
    # Basic negative
    "what are you {action}", "why did you {action}", "we already lost this", "just ff already",
    "stop {action} please", "how did you {action}", "why is no one {action}", "this team is {negative_adj}",
    "you're {negative_adj} them", "quit {action} alone", "where's the {action} {target}",
    "we have no {action}", "why didn't you {action}", "we're {negative_adj} {action}",
    "stop {action} without {action}", "we keep {negative_adj} {action}", "team isn't {action}",
    "why are you {action} there", "this {action} is bad", "we're playing like {negative_adj}",
    
    # Enhanced questioning/frustration patterns (NEW - for higher confidence)
    "what are you guys doing", "what are you guys {action}", "what are you guys {action} there",
    "what are you guys {action} now", "what are you guys {action} here", "what are you guys {action} this",
    "bro what are you guys doing", "bro what are you guys {action}", "bro what are you guys {action} there",
    "what's wrong with you guys", "what's wrong with you", "what's wrong with this team",
    "can you guys not {action}", "can you guys not {action} for like", "can you guys not {action} for once",
    "why would you guys do that", "why would you do that", "why would you guys {action}",
    "why would you {action}", "why would you guys {action} that", "why would you {action} that",
    "bro what are you guys {action}", "bro what are you guys {action} there", "bro what are you guys {action} now",
    "what are you guys holding", "what are you guys {action} there", "what are you guys {action} now",
    "what are you guys {action} here", "what are you guys {action} this", "what are you guys {action} that",
    
    # Specific frustrated patterns from user examples (NEW - addressing misclassification)
    "but if you guys can just {action} we can win", "but you guys can just {action} we'll win",
    "if you guys could just {action} we can win", "can you guys just {action}",
    "can you guys just {action} for once", "can you guys just {action} please",
    "why aren't we {action}", "can we not {action}", "can you {action}",
    "why aren't you {action}", "why aren't you {action}-ing", "why aren't you {action}ing",
    "why are the {action} coming in so late", "can you {action}", "why can't you {action}",
    "why are you {action} so fast", "why aren't you {action}", "why aren't you {action}ing",
    "can you just {action}", "can you just {action} something", "can you just {action}",
    "why can't you just {action}", "why can't you just {action} something", "why can't you just {action}",
    "can you please {action}", "can you please {action} something", "can you please {action}",
    "why won't you {action}", "why won't you {action} something", "why won't you {action}",
    "can you at least {action}", "can you at least {action} something", "can you at least {action}",
    "why don't you {action}", "why don't you {action} something", "why don't you {action}",
    "can you just {action} to help", "can you just {action} to do something", "can you just {action} to be useful",
    "why can't you just {action} to help", "why can't you just {action} to do something", "why can't you just {action} to be useful",
    "can you please {action} to help", "can you please {action} to do something", "can you please {action} to be useful",
    "why won't you {action} to help", "why won't you {action} to do something", "why won't you {action} to be useful",
    "can you at least {action} to help", "can you at least {action} to do something", "can you at least {action} to be useful",
    "why don't you {action} to help", "why don't you {action} to do something", "why don't you {action} to be useful",
    "can you just {action} to help us", "can you just {action} to do something useful", "can you just {action} to be useful to the team",
    "why can't you just {action} to help us", "why can't you just {action} to do something useful", "why can't you just {action} to be useful to the team",
    "can you please {action} to help us", "can you please {action} to do something useful", "can you please {action} to be useful to the team",
    "why won't you {action} to help us", "why won't you {action} to do something useful", "why won't you {action} to be useful to the team",
    "can you at least {action} to help us", "can you at least {action} to do something useful", "can you at least {action} to be useful to the team",
    "why don't you {action} to help us", "why don't you {action} to do something useful", "why don't you {action} to be useful to the team",
    "can you just {action} to help us win", "can you just {action} to do something useful for once", "can you just {action} to be useful to the team for once",
    "why can't you just {action} to help us win", "why can't you just {action} to do something useful for once", "why can't you just {action} to be useful to the team for once",
    "can you please {action} to help us win", "can you please {action} to do something useful for once", "can you please {action} to be useful to the team for once",
    "why won't you {action} to help us win", "why won't you {action} to do something useful for once", "why won't you {action} to be useful to the team for once",
    "can you at least {action} to help us win", "can you at least {action} to do something useful for once", "can you at least {action} to be useful to the team for once",
    "why don't you {action} to help us win", "why don't you {action} to do something useful for once", "why don't you {action} to be useful to the team for once",
    "can you just {action} to help us win this", "can you just {action} to do something useful for once in your life", "can you just {action} to be useful to the team for once in your life",
    "why can't you just {action} to help us win this", "why can't you just {action} to do something useful for once in your life", "why can't you just {action} to be useful to the team for once in your life",
    "can you please {action} to help us win this", "can you please {action} to do something useful for once in your life", "can you please {action} to be useful to the team for once in your life",
    "why won't you {action} to help us win this", "why won't you {action} to do something useful for once in your life", "why won't you {action} to be useful to the team for once in your life",
    "can you at least {action} to help us win this", "can you at least {action} to do something useful for once in your life", "can you at least {action} to be useful to the team for once in your life",
    "why don't you {action} to help us win this", "why don't you {action} to do something useful for once in your life", "why don't you {action} to be useful to the team for once in your life",
    "can you just {action} to help us win this game", "can you just {action} to do something useful for once in your life please", "can you just {action} to be useful to the team for once in your life please",
    "why can't you just {action} to help us win this game", "why can't you just {action} to do something useful for once in your life please", "why can't you just {action} to be useful to the team for once in your life please",
    "can you please {action} to help us win this game", "can you please {action} to do something useful for once in your life please", "can you please {action} to be useful to the team for once in your life please",
    "why won't you {action} to help us win this game", "why won't you {action} to do something useful for once in your life please", "why won't you {action} to be useful to the team for once in your life please",
    "can you at least {action} to help us win this game", "can you at least {action} to do something useful for once in your life please", "can you at least {action} to be useful to the team for once in your life please",
    "why don't you {action} to help us win this game", "why don't you {action} to do something useful for once in your life please", "why don't you {action} to be useful to the team for once in your life please",
    
    # Defeat and hopelessness expressions (NEW)
    "it's over", "yeah it's over", "this is done", "we're done", "we're finished",
    "we're cooked", "we're toast", "we're screwed", "we're doomed", "we're dead",
    "this is unwinnable", "unwinnable", "can't win this", "impossible to win",
    "this is hopeless", "no chance", "zero chance", "we're losing", "we lost",
    "game over", "gg", "good game", "that's it", "we're out", "we're done for",
    "it's over here", "yeah it's over here", "this is done here", "we're done here",
    "we're finished here", "we're cooked here", "we're toast here", "we're screwed here",
    "we're doomed here", "we're dead here", "this is unwinnable here", "unwinnable here",
    "can't win this here", "impossible to win here", "this is hopeless here",
    "no chance here", "zero chance here", "we're losing here", "we lost here",
    "game over here", "gg here", "good game here", "that's it here", "we're out here",
    "we're done for here", "this is unwindable", "this is unwinnable", "unwindable",
    "yeah this is done", "yeah we're done", "yeah we're finished", "yeah we're cooked",
    "yeah we're toast", "yeah we're screwed", "yeah we're doomed", "yeah we're dead",
    "yeah this is unwinnable", "yeah unwinnable", "yeah can't win this",
    "yeah impossible to win", "yeah this is hopeless", "yeah no chance", "yeah zero chance",
    "yeah we're losing", "yeah we lost", "yeah game over", "yeah gg", "yeah good game",
    "yeah that's it", "yeah we're out", "yeah we're done for",
    "this is {negative_adj}", "we're {negative_adj}", "this team is {negative_adj}",
    
    # Carrying frustration (REFINED - only frustration/obligation, not confidence)
    "i have to carry", "i'm carrying", "carrying so hard", "carry this team",
    "i'm the only one", "doing everything myself", "1v5", "one v five",
    "i don't have a team", "no team", "solo queue", "solo q", "solo",
    "looks like i'm going to have to carry", "gonna have to carry",
    "carry another game", "carry again", "always carrying", "constantly carrying",
    "carry every game", "carry every match", "carry every round",
    "i have to carry so hard to win", "i have to carry so hard", "carrying so hard to win",
    "looks like i'm going to have to carry it", "looks like i'm going to have to carry it another game",
    "gonna have to carry it", "gonna have to carry it another game", "have to carry it",
    "have to carry it another game", "going to have to carry", "going to have to carry it",
    "going to have to carry it another game", "will have to carry", "will have to carry it",
    "will have to carry it another game", "need to carry", "need to carry it",
    "need to carry it another game", "forced to carry", "forced to carry it",
    "forced to carry it another game", "stuck carrying", "stuck carrying it",
    "stuck carrying it another game", "always have to carry", "always have to carry it",
    "always have to carry it another game", "constantly have to carry", "constantly have to carry it",
    "constantly have to carry it another game", "every game i carry", "every match i carry",
    "every round i carry", "i carry every game", "i carry every match", "i carry every round","aim labs is free",
    
    # Frustration-specific carrying patterns (more specific to avoid conflicts)
    "i'm tired of carrying", "sick of carrying", "done carrying", "over carrying",
    "carrying is exhausting", "carrying is tiring", "carrying is frustrating",
    "why do i always have to carry", "why am i always carrying", "why do i keep carrying",
    "i shouldn't have to carry", "i shouldn't be carrying", "i don't want to carry",
    "i don't want to be carrying", "i hate carrying", "i hate having to carry",
    "carrying is annoying", "carrying is stupid", "carrying is pointless",
    "this team makes me carry", "this team forces me to carry", "this team requires me to carry",
    "this is a 1v5", "this is one v five", "playing 1v5", "playing one v five",
    "it's a 1v5", "it's one v five", "basically 1v5", "basically one v five",
    "essentially 1v5", "essentially one v five", "practically 1v5", "practically one v five",
    "i don't have a team game", "no team game", "solo queue game", "solo q game",
    "solo game", "no teammates", "no team mates", "team is useless", "team is garbage",
    "team is trash", "team is bad", "team is awful", "team is terrible", "team is horrible",
    "i have to {action} so hard to win", "looks like i'm going to have to {action}",
    "looks like i'm going to have to {action} another game",
    
    # Frustration expressions
    "we're throwing", "we're feeding", "we're losing", "we're behind", "we're down",
    "we're {negative_adj} this", "we're {negative_adj} hard", "we're {negative_adj} bad",
    "we're {negative_adj} terrible", "we're {negative_adj} awful",
    
    # Specific complaints
    "no one is {action}", "everyone is {action}", "why is everyone {action}",
    "stop {action} like that", "don't {action} there", "why {action} there",
    "that {action} was {negative_adj}", "this {action} is {negative_adj}",
    "we're {negative_adj} at {action}", "we're {negative_adj} on {action}",
    
    # Game state complaints
    "we're losing rounds", "we're down rounds", "we're behind", "we're losing",
    "we're {negative_adj} this game", "we're {negative_adj} this match",
    "we're {negative_adj} this round", "we're {negative_adj} this half",
    
    # Team coordination issues
    "no coordination", "no teamwork", "no communication", "no strategy",
    "we're not {action} together", "we're not {action} as a team", "we're not {action} properly",
    "we need to {action} better", "we need to {action} more", "we need to {action} less",
    
    # Performance complaints
    "we're {negative_adj} at {action}", "we're {negative_adj} with {action}",
    "we're {negative_adj} on {action}", "we're {negative_adj} for {action}",
    "we're {negative_adj} because of {action}", "we're {negative_adj} due to {action}",
    
    # Additional defeat patterns
    "we're getting {negative_adj}", "getting {negative_adj}", "this is {negative_adj}",
    "we're {negative_adj}", "this team is {negative_adj}", "we're {negative_adj} this",
    "we're {negative_adj} hard", "we're {negative_adj} bad", "we're {negative_adj} terrible"
]

NEGATIVE_ACTIONS = [
    "doing", "peek", "throw", "feed", "rush", "save", "plant", "defuse",
    "watching", "listening", "rotating", "pushing", "retreating", "buying",
    "saving", "wasting", "losing", "missing", "dying", "feeding",
    "work", "trying", "play", "perform", "execute",
    # Specific actions from problematic examples
    "get a single kill", "do your jobs", "not die for two seconds", "using our utility",
    "die for two seconds", "do your job", "entering", "entry-ing", "flashing",
    "coming in so late", "hold the site", "dying so fast", "using utility", "helping",
    "do something", "help", "play", "try", "be useful", "help us", "do something useful",
    "be useful to the team", "help us win", "do something useful for once", "be useful to the team for once",
    "help us win this", "do something useful for once in your life", "be useful to the team for once in your life",
    "help us win this game", "do something useful for once in your life please", "be useful to the team for once in your life please",
    "help us win this game for once", "do something useful for once in your life please for once", "be useful to the team for once in your life please for once"
    # Note: Removed "carry" and "carrying" from negative actions to avoid conflicts with positive confidence
]

NEGATIVE_ADJECTIVES = [
    "throwing", "feeding", "bad", "awful", "terrible", "horrible", "useless",
    "garbage", "trash", "pathetic", "disappointing", "frustrating", "annoying",
    "cooked", "toast", "screwed", "doomed", "dead", "finished", "done", "over",
    "unwinnable", "hopeless", "destroyed", "stomped", "rolled", "dominated",
    "embarrassing", "disappointing", "awful", "terrible", "horrible", "pathetic",
    "unwindable", "impossible", "lost", "losing", "behind", "down", "out",
    "solo", "alone", "isolated", "abandoned", "left", "hanging", "stuck",
    "forced", "constantly", "always", "every", "every game", "every match",
    "every round", "hard", "so hard", "too hard"
    # Note: Removed "carrying" and "carry" from negative adjectives to avoid conflicts with positive confidence
]

# Toxic sentiment templates and vocabulary
TOXIC_TEMPLATES = [
    # Direct derogatory language patterns
    "fuck you", "fuck off", "go fuck yourself", "you're a fucking {insult}",
    "you fucking {toxic_adj}", "fucking {insult}", "you're fucking {toxic_adj}",
    "fucking {toxic_adj} {insult}", "you {insult} fucking {toxic_adj}",
    
    # Basic toxic
    "you're {toxic_adj}", "uninstall the game", "{toxic_adj} teammates", "you're so {toxic_adj}",
    "{toxic_adj} player", "worst team ever", "delete the game {insult}", "useless {target}",
    "go back to {rank}", "you're {action} on purpose", "stop {action} {insult}", "literal {toxic_adj}",
    "afk {insult}", "stupid {agent}", "{agent} diff so hard", "your {action} is {toxic_adj}",
    "{action} harder {insult}", "wasting my {action} you {insult}", "{insult} team", "kill yourself {insult}",
    
    # Direct personal attacks
    "you {toxic_adj} {insult}", "you're a {toxic_adj} {insult}", "you {insult} {toxic_adj}",
    "you're {toxic_adj} {insult}", "you {insult} {toxic_adj} {insult}", "you're {toxic_adj} {insult} {insult}",
    "you {insult} {insult}", "you're {insult} {insult}", "you {insult} {insult} {insult}",
    "you're a piece of {insult}", "you're {insult}", "you're a {insult}",
    "you're a {insult} {insult}", "you're a {insult} {insult} {insult}",
    
    # Team/player attacks
    "this {insult} team", "this {toxic_adj} team", "this {insult} {insult} team",
    "worst {insult} team ever", "most {toxic_adj} team", "most {insult} team",
    "you're all {toxic_adj}", "you're all {insult}", "you're all {toxic_adj} {insult}",
    "everyone is {toxic_adj}", "everyone is {insult}", "everyone is {toxic_adj} {insult}",
    "you're all {insult} {insult}", "everyone is {insult} {insult}",
    
    # Game-related toxicity
    "uninstall {insult}", "delete {insult}", "quit {insult}", "leave {insult}",
    "go {action} yourself {insult}", "go {action} {insult}", "go {action} {insult} {insult}",
    "you {insult} {action}", "you {insult} {action} {insult}", "you {insult} {action} {insult} {insult}",
    "go {action} {insult} {insult}", "go {action} {insult} {insult} {insult}",
    
    # Rank shaming
    "go back to {rank} {insult}", "you belong in {rank} {insult}", "you're {rank} {insult}",
    "you're {rank} {insult} {insult}", "you're {rank} {insult} {insult} {insult}",
    "you're {rank} {insult} {insult} {insult} {insult}",
    "you're {rank} {insult} {insult} {insult} {insult} {insult}",
    
    # Performance attacks
    "you {insult} at {action}", "you {insult} at {action} {insult}", "you {insult} at {action} {insult} {insult}",
    "you're {insult} at {action}", "you're {insult} at {action} {insult}", "you're {insult} at {action} {insult} {insult}",
    "you {insult} {action}", "you {insult} {action} {insult}", "you {insult} {action} {insult} {insult}",
    "your {action} is {insult}", "your {action} is {insult} {insult}", "your {action} is {insult} {insult} {insult}",
    
    # Extreme toxicity
    "you {insult} {insult} {insult}", "you {insult} {insult} {insult} {insult}",
    "you {insult} {insult} {insult} {insult} {insult}", "you {insult} {insult} {insult} {insult} {insult} {insult}",
    "you're {insult} {insult} {insult}", "you're {insult} {insult} {insult} {insult}",
    "you're {insult} {insult} {insult} {insult} {insult}", "you're {insult} {insult} {insult} {insult} {insult} {insult}",
    "you {insult} {insult} {insult} {insult} {insult} {insult} {insult}",
    "you're {insult} {insult} {insult} {insult} {insult} {insult} {insult}",
    
    # Direct derogatory language with variations
    "fuck you {insult}", "fuck off {insult}", "go fuck yourself {insult}",
    "you're a fucking {insult} {insult}", "you fucking {insult} {insult}",
    "fucking {insult} {insult}", "you're fucking {insult} {insult}",
    "fucking {insult} {insult} {insult}", "you {insult} fucking {insult} {insult}",
    
    # Death threats and extreme language
    "kill yourself {insult}", "kys {insult}", "go die {insult}", "you should die {insult}",
    "you deserve to die {insult}", "you're a waste of {insult}", "you're a {insult} of space",
    "you're a {insult} of oxygen", "you're a {insult} of life", "you're a {insult}",
    "you're an {insult}", "you're {insult}", "you're {insult} {insult}",
    
    # Personal attacks with multiple insults
    "you're a {insult} {insult} {insult}", "you're a {insult} {insult} {insult} {insult}",
    "you're a {insult} {insult} {insult} {insult} {insult}", "you're a {insult} {insult} {insult} {insult} {insult} {insult}",
    "you {insult} {insult} {insult} {insult} {insult} {insult} {insult}",
    "you're {insult} {insult} {insult} {insult} {insult} {insult} {insult}"
]

TOXIC_ADJECTIVES = [
    "trash", "garbage", "dogshit", "braindead", "retarded", "stupid", "idiotic",
    "pathetic", "useless", "worthless", "awful", "terrible", "horrible", "disgusting",
    "fucking", "fucking trash", "fucking garbage", "fucking terrible", "fucking awful",
    "fucking pathetic", "fucking useless", "fucking worthless", "fucking stupid",
    "fucking idiotic", "fucking braindead", "fucking retarded", "fucking disgusting",
    "fucking horrible", "fucking terrible", "fucking awful", "fucking pathetic",
    "fucking useless", "fucking worthless", "fucking stupid", "fucking idiotic",
    "fucking braindead", "fucking retarded", "fucking disgusting", "fucking horrible"
]

INSULTS = [
    "noob", "loser", "clown", "idiot", "moron", "dumbass", "retard", "trash",
    "garbage", "scum", "filth", "waste", "failure", "disappointment", "shit",
    "piece of shit", "asshole", "dickhead", "bastard", "bitch", "whore", "slut",
    "cunt", "faggot", "nigger", "kike", "chink", "spic", "wetback", "towelhead",
    "sandnigger", "raghead", "camel jockey", "terrorist", "bomber", "suicide bomber",
    "mass murderer", "serial killer", "rapist", "pedophile", "child molester",
    "fucking noob", "fucking loser", "fucking clown", "fucking idiot",
    "fucking moron", "fucking dumbass", "fucking retard", "fucking trash",
    "fucking garbage", "fucking scum", "fucking filth", "fucking waste",
    "fucking failure", "fucking disappointment", "fucking shit", "fucking piece of shit",
    "fucking asshole", "fucking dickhead", "fucking bastard", "fucking bitch",
    "fucking whore", "fucking slut", "fucking cunt", "fucking faggot",
    "fucking nigger", "fucking kike", "fucking chink", "fucking spic",
    "fucking wetback", "fucking towelhead", "fucking sandnigger", "fucking raghead",
    "fucking camel jockey", "fucking terrorist", "fucking bomber", "fucking suicide bomber",
    "fucking mass murderer", "fucking serial killer", "fucking rapist", "fucking pedophile",
    "fucking child molester"
]

RANKS = [
    "bronze", "iron", "silver", "gold", "plastic", "wood", "paper"
]

# Variation generators
PUNCTUATION_VARIANTS = ["", ".", "!", "!!", "!!!", "?", "??"]
CASE_VARIANTS = ["lower", "upper", "title", "mixed"]

def generate_variations(text: str, num_variations: int = 3) -> List[str]:
    """Generate variations of a text with different punctuation and case"""
    variations = [text]
    
    for _ in range(num_variations - 1):
        variant = text
        
        # Add random punctuation
        if random.random() < 0.3:
            variant += random.choice(PUNCTUATION_VARIANTS)
        
        # Change case
        case_style = random.choice(CASE_VARIANTS)
        if case_style == "upper":
            variant = variant.upper()
        elif case_style == "title":
            variant = variant.title()
        elif case_style == "mixed":
            # Random capitalization
            variant = ''.join(c.upper() if random.random() < 0.3 else c for c in variant)
        
        variations.append(variant)
    
    return list(set(variations))  # Remove duplicates

def generate_realistic_variations(base_text: str, num_variations: int = 5) -> List[str]:
    """Generate ultra-realistic chat variations with comprehensive patterns"""
    variations = [base_text]
    
    # Comprehensive typo and abbreviation system
    replacements = {
        # Common gaming abbreviations
        "you": ["u", "you", "ya", "yall"],
        "your": ["ur", "your", "ya"],
        "good": ["gd", "gud", "good", "gj"],
        "nice": ["nice", "nise", "noice", "ns"],
        "team": ["team", "tm", "squad"],
        "round": ["round", "rd", "r"],
        "great": ["great", "grt", "gr8"],
        "awesome": ["awesome", "awsome", "awe"],
        "beautiful": ["beautiful", "beaut", "beau"],
        "perfect": ["perfect", "perf", "prf"],
        "excellent": ["excellent", "excel", "exc"],
        "amazing": ["amazing", "amaz", "amzn"],
        "incredible": ["incredible", "incr", "inc"],
        "clutch": ["clutch", "cltch", "cl"],
        "shot": ["shot", "sht", "sh"],
        "play": ["play", "ply", "pl"],
        "bro": ["bro", "bruh"],
        "dude": ["dude", "dud"],
        "smooth": ["smooth", "smth"],
        "clean": ["clean", "cln"],
        "crispy": ["crispy", "crisp"],
        "sick": ["sick", "sik"],
        "nasty": ["nasty", "nsty"],
        "filthy": ["filthy", "filth"],
        "insane": ["insane", "insn"],
        "cracked": ["cracked", "crack"],
        
        # Defeat and carrying abbreviations
        "carry": ["carry", "cary", "carr"],
        "carrying": ["carrying", "carying", "carrin"],
        "unwinnable": ["unwinnable", "unwinable", "unwinn"],
        "unwindable": ["unwindable", "unwind", "unwin"],
        "impossible": ["impossible", "impos", "imposible"],
        "hopeless": ["hopeless", "hoples", "hoples"],
        "cooked": ["cooked", "cookd", "cook"],
        "toast": ["toast", "toas", "toas"],
        "screwed": ["screwed", "screwd", "screw"],
        "doomed": ["doomed", "doomd", "doom"],
        "finished": ["finished", "finishd", "finish"],
        "destroyed": ["destroyed", "destroyd", "destroy"],
        "stomped": ["stomped", "stompd", "stomp"],
        "rolled": ["rolled", "rolld", "roll"],
        "dominated": ["dominated", "dominad", "dominate"],
        
        # Toxic abbreviations
        "trash": ["trash", "trsh", "tr"],
        "garbage": ["garbage", "garb", "gb"],
        "terrible": ["terrible", "terr", "ter"],
        "awful": ["awful", "awfl", "aw"],
        "horrible": ["horrible", "horr"],
        "pathetic": ["pathetic", "path"],
        "useless": ["useless", "usls"],
        "worthless": ["worthless", "worth"],
        "disgusting": ["disgusting", "disg"],
        "retarded": ["retarded", "retard"],
        "braindead": ["braindead", "brain"],
        "idiotic": ["idiotic", "idiot"],
        "stupid": ["stupid", "stup", "st"],
        "noob": ["noob", "nub", "n00b"],
        "loser": ["loser", "losr"],
        "clown": ["clown", "clwn"],
        "moron": ["moron", "morn"],
        "dumbass": ["dumbass", "dumb"],
        "failure": ["failure", "fail"],
        "disappointment": ["disappointment", "disapp"],
        "uninstall": ["uninstall", "uninst", "del"],
        "delete": ["delete", "del"],
        "quit": ["quit", "qt"],
        "leave": ["leave", "lv"],
        "bronze": ["bronze", "brnz", "br"],
        "silver": ["silver", "slvr"],
        "gold": ["gold", "gld"],
        "iron": ["iron", "irn"],
        "plastic": ["plastic", "plst"],
        "wood": ["wood", "wd"],
        "paper": ["paper", "ppr"],
        
        # Common chat speak
        "because": ["bc", "bcuz", "because", "cuz"],
        "something": ["smth", "sth", "something"],
        "nothing": ["nth", "nothing", "nada"],
        "really": ["rly", "really", "rlly"],
        "probably": ["prob", "probably", "probs"],
        "definitely": ["def", "definitely", "deff"],
        "actually": ["acc", "actually", "act"],
        "literally": ["lit", "literally", "ltr"],
        "going": ["gonna", "going", "goin"],
        "have": ["have", "hav", "hve"],
        "to": ["to", "2", "too"],
        "the": ["the", "da", "teh"],
        "and": ["and", "&", "n"],
        "are": ["are", "r", "ar"],
        "is": ["is", "s", "iz"],
        "this": ["this", "dis", "tis"],
        "that": ["that", "dat", "tat"],
        "with": ["with", "w/", "wit"],
        "for": ["for", "4", "fr"]
    }
    
    # Apply replacements
    for original, alternatives in replacements.items():
        if original in base_text.lower():
            for alt in alternatives:
                if alt != original:
                    new_text = base_text.lower().replace(original, alt)
                    if new_text != base_text:
                        variations.append(new_text)
    
    # Add punctuation variations
    punctuation_variants = ["", ".", "!", "!!", "!!!", "?", "??", "...", ".,"]
    for punct in punctuation_variants:
        variations.append(base_text + punct)
    
    # Case variations
    variations.extend([
        base_text.upper(),
        base_text.lower(),
        base_text.title(),
        ''.join(c.upper() if random.random() < 0.3 else c for c in base_text)
    ])
    
    # Typo variations (realistic gaming typos)
    if len(base_text) > 3:
        # Double letter typos
        for i, char in enumerate(base_text):
            if char.isalpha() and random.random() < 0.1:
                typo = base_text[:i] + char + char + base_text[i+1:]
                variations.append(typo)
        
        # Missing letter typos
        for i in range(len(base_text)):
            if random.random() < 0.1:
                typo = base_text[:i] + base_text[i+1:]
                if len(typo) > 2:
                    variations.append(typo)
    
    # Remove duplicates and limit
    return list(set(variations))[:num_variations]

def expand_template(template: str, vocab_dict: Dict[str, List[str]]) -> List[str]:
    """Expand a template with vocabulary substitutions"""
    expanded = []
    
    # Generate multiple variations
    for _ in range(5):  # 5 variations per template
        text = template
        
        # Replace placeholders
        for placeholder, vocab_list in vocab_dict.items():
            if f"{{{placeholder}}}" in text:
                text = text.replace(f"{{{placeholder}}}", random.choice(vocab_list))
        
        # Generate variations
        expanded.extend(generate_variations(text, 2))
    
    return expanded

def advanced_template_expansion(template: str, vocab_dict: Dict[str, List[str]], iterations: int = 10) -> List[str]:
    """Advanced template expansion with multiple passes and variations"""
    expanded = set()
    
    for _ in range(iterations):
        text = template
        
        # Multi-pass replacement for nested templates
        for _ in range(3):  # Multiple passes for complex templates
            for placeholder, vocab_list in vocab_dict.items():
                if f"{{{placeholder}}}" in text:
                    replacement = random.choice(vocab_list)
                    text = text.replace(f"{{{placeholder}}}", replacement)
        
        # Generate variations of the expanded text
        variations = generate_realistic_variations(text, 5)
        expanded.update(variations)
    
    return list(expanded)

# Quality validation
def validate_sample_quality(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate and filter samples for quality"""
    validated = []
    seen_texts = set()
    
    for sample in samples:
        text = sample['text'].strip().lower()
        
        # Skip if too short or too long
        if len(text) < 2 or len(text) > 200:
            continue
            
        # Skip exact duplicates
        if text in seen_texts:
            continue
        
        # Skip if just punctuation or numbers
        if re.match(r'^[^a-zA-Z]*$', text):
            continue
            
        # Skip if template wasn't properly filled
        if '{' in text or '}' in text:
            continue
            
        seen_texts.add(text)
        validated.append(sample)
    
    return validated

def generate_positive_samples(num_samples: int = 2000) -> List[Dict[str, Any]]:
    """Generate positive sentiment samples"""
    logger.info(f"Starting positive sample generation (target: {num_samples})")
    start_time = time.time()
    samples = []
    
    # Use comprehensive base samples
    base_samples = POSITIVE_BASE_SAMPLES
    
    logger.info(f"Processing {len(base_samples)} base positive samples...")
    # Add base samples with variations
    for i, sample in enumerate(base_samples):
        if i % 5 == 0:
            logger.info(f"Processing base sample {i+1}/{len(base_samples)}: '{sample}'")
        samples.extend([{"text": var, "label": 0} for var in generate_variations(sample, 3)])
    
    logger.info(f"Generated {len(samples)} samples from base samples")
    
    # Expand templates
    logger.info(f"Expanding {len(POSITIVE_TEMPLATES)} positive templates...")
    for i, template in enumerate(POSITIVE_TEMPLATES):
        if i % 5 == 0:
            logger.info(f"Processing template {i+1}/{len(POSITIVE_TEMPLATES)}: '{template}'")
        vocab_dict = {
            "action": POSITIVE_ACTIONS,
            "target": ["team", "guys", "bro", "man", "dude"],
            "agent": AGENTS,
            "positive_adj": POSITIVE_ADJECTIVES,
            "position": POSITIONS
        }
        expanded = expand_template(template, vocab_dict)
        samples.extend([{"text": text, "label": 0} for text in expanded])
    
    logger.info(f"Generated {len(samples)} samples after template expansion")
    
    # Ensure we have enough samples by generating more if needed
    logger.info(f"Current sample count: {len(samples)}, target: {num_samples}")
    if len(samples) < num_samples:
        needed = num_samples - len(samples)
        logger.info(f"Need {needed} more samples, generating additional...")
        
        # Generate additional samples using templates
        additional_samples = []
        for i in range(needed // 10 + 1):  # Generate in batches
            template = random.choice(POSITIVE_TEMPLATES)
            vocab_dict = {
                "action": POSITIVE_ACTIONS,
                "target": ["team", "guys", "bro", "man", "dude"],
                "agent": AGENTS,
                "positive_adj": POSITIVE_ADJECTIVES,
                "position": POSITIONS
            }
            expanded = expand_template(template, vocab_dict)
            additional_samples.extend([{"text": text, "label": 0} for text in expanded[:10]])
            
            if len(additional_samples) >= needed:
                break
        
        samples.extend(additional_samples[:needed])
        logger.info(f"Added {min(needed, len(additional_samples))} additional samples")
    
    elapsed = time.time() - start_time
    final_count = min(len(samples), num_samples)
    logger.info(f"Positive samples complete: {final_count} samples in {elapsed:.2f}s")
    return samples[:num_samples]

def generate_neutral_samples(num_samples: int = 2000) -> List[Dict[str, Any]]:
    """Generate neutral sentiment samples"""
    logger.info(f"Starting neutral sample generation (target: {num_samples})")
    start_time = time.time()
    samples = []
    
    # Base neutral samples
    base_samples = [
        "enemy spotted a main", "one heaven", "three pushing mid", "they're rushing b long",
        "rotate to a now", "save your guns this round", "eco this round", "force buy next round",
        "watch flank", "spike down b main", "last one is lit 80", "reloading cover me",
        "jett updrafted mid", "sage wall a main", "omen tp behind us", "plant default",
        "ult ready use it this round", "play post plant", "smokes down", "don't peek hold crossfire",
        
        # False positive fixes - single words that should be neutral
        "hmm", "ow", "ouch", "oh", "ah", "um", "uh", "you", "the", "it", "and", "or", "but",
        "here", "there", "when", "where", "what", "how", "why", "this", "that",
        
        # Common neutral expressions that were misclassified
        "hmm okay", "hmm interesting", "hmm let me think", "hmm not sure", "hmm maybe",
        "ow that hurt", "ow my back", "ow sorry", "ouch that stings", "ouch clumsy me",
        "oh I see", "oh okay", "oh right", "oh really", "oh interesting", "oh well",
        "ah I understand", "ah that makes sense", "ah okay", "ah right",
        "um actually", "um maybe", "um I think", "um not sure", "um okay",
        "uh yeah", "uh okay", "uh sure", "uh maybe", "uh right",
        
        # Neutral statements that were misclassified
        "you know what", "you can do this", "you should try that", "you might be right",
        "I need to do something", "I should check that", "I want to try this",
        "let me think about it", "not quite sure", "maybe we should", "I think so",
        "probably right", "sounds good", "makes sense", "fair enough",
        
        # Gaming neutral expressions
        "nice try team", "good effort", "almost had it", "close round",
        "gg everyone", "well played", "good game", "thanks team"
    ]
    
    # Add base samples with variations
    for sample in base_samples:
        samples.extend([{"text": var, "label": 1} for var in generate_variations(sample, 3)])
    
    # Expand templates
    for template in NEUTRAL_TEMPLATES:
        vocab_dict = {
            "position": POSITIONS,
            "number": ["one", "two", "three", "four", "five"],
            "weapon": WEAPONS,
            "health": ["20", "30", "40", "50", "60", "70", "80", "90"],
            "agent": AGENTS,
            "action": NEUTRAL_ACTIONS
        }
        expanded = expand_template(template, vocab_dict)
        samples.extend([{"text": text, "label": 1} for text in expanded])
    
    # Ensure we have enough samples
    while len(samples) < num_samples:
        template = random.choice(NEUTRAL_TEMPLATES)
        vocab_dict = {
            "position": POSITIONS,
            "number": ["one", "two", "three", "four", "five"],
            "weapon": WEAPONS,
            "health": ["20", "30", "40", "50", "60", "70", "80", "90"],
            "agent": AGENTS,
            "action": NEUTRAL_ACTIONS
        }
        expanded = expand_template(template, vocab_dict)
        samples.extend([{"text": text, "label": 1} for text in expanded[:10]])
    
    return samples[:num_samples]

def create_frustrated_ability_dataset() -> List[Dict[str, Any]]:
    """Create a specialized dataset for frustrated ability requests"""
    frustrated_samples = []
    
    # All the base samples we defined above
    for sample in NEGATIVE_BASE_SAMPLES:
        frustrated_samples.append({"text": sample, "label": 2})
        
        # Generate variations
        variations = generate_realistic_variations(sample, 5)
        for var in variations:
            frustrated_samples.append({"text": var, "label": 2})
    
    # Agent-specific frustrated templates
    agent_templates = [
        "{agent} can you {ability}",
        "{agent} can you {ability} for once", 
        "{agent} where's your {ability}",
        "{agent} use your {ability}",
        "{agent} please {ability}",
        "{agent} just {ability}",
        "can you {ability} {agent}",
        "{agent} why no {ability}",
        "{agent} your {ability}",
        "{agent} {ability} please",
        "why aren't you {ability}ing {agent}",
        "can you please {ability} {agent}",
        "can you just {ability} {agent}",
        "can you at least {ability} {agent}",
        "{agent} do your job and {ability}",
        "{agent} help us {ability}",
        "{agent} we need you to {ability}"
    ]
    
    # Agent abilities mapping
    agent_abilities = {
        "Breach": ["flash", "stun", "aftershock", "fault line"],
        "Jett": ["entry", "dash", "smoke", "updraft"],
        "Omen": ["smoke", "tp", "paranoia", "ult"],
        "Sage": ["heal", "res", "wall", "slow"],
        "Sova": ["dart", "drone", "shock", "ult"],
        "Cypher": ["trip", "cam", "cage", "ult"],
        "Phoenix": ["flash", "wall", "molly", "ult"],
        "Reyna": ["dismiss", "flash", "heal", "ult"],
        "Raze": ["nade", "satchel", "boom bot", "ult"],
        "Killjoy": ["turret", "alarmbot", "molly", "ult"],
        "Skye": ["dog", "flash", "heal", "ult"],
        "Yoru": ["tp", "flash", "clone", "ult"],
        "Astra": ["smoke", "suck", "stun", "ult"],
        "Chamber": ["tp", "slow", "op", "ult"],
        "Neon": ["sprint", "wall", "stun", "ult"],
        "Fade": ["prowler", "seize", "haunt", "ult"],
        "Harbor": ["wall", "orb", "cascade", "ult"],
        "Gekko": ["wingman", "dizzy", "mosh", "ult"],
        "Deadlock": ["net", "wall", "sound", "ult"],
        "Iso": ["shield", "wall", "contingency", "ult"],
        "Clove": ["smoke", "decay", "ruse", "ult"],
        "Vyse": ["flash", "trap", "wall", "ult"],
        "Tejo": ["flash", "util", "ability", "ult"]
    }
    
    # Generate agent-specific frustrated requests
    for agent, abilities in agent_abilities.items():
        for ability in abilities:
            for template in agent_templates:
                text = template.format(agent=agent, ability=ability)
                frustrated_samples.append({"text": text, "label": 2})
                
                # Add lowercase version
                text_lower = template.format(agent=agent.lower(), ability=ability)
                frustrated_samples.append({"text": text_lower, "label": 2})
    
    return frustrated_samples

def generate_negative_samples(num_samples: int = 50000) -> List[Dict[str, Any]]:  # Increased for better coverage
    """Generate negative sentiment samples with heavy focus on frustrated ability requests"""
    samples = []
    
    # Add existing negative base samples
    for sample in NEGATIVE_BASE_SAMPLES:
        variations = generate_realistic_variations(sample, 8)  # More variations
        samples.extend([{"text": var, "label": 2} for var in variations])
    
    # Add frustrated ability dataset
    frustrated_samples = create_frustrated_ability_dataset()
    samples.extend(frustrated_samples)
    
    # Expand templates
    for template in NEGATIVE_TEMPLATES:
        vocab_dict = {
            "action": NEGATIVE_ACTIONS,
            "target": ["team", "guys", "bro", "man", "dude"],
            "agent": AGENTS,
            "negative_adj": NEGATIVE_ADJECTIVES,
            "position": POSITIONS
        }
        expanded = expand_template(template, vocab_dict)
        # Apply realistic variations to expanded templates
        realistic_expanded = []
        for text in expanded:
            realistic_expanded.extend(generate_realistic_variations(text, 3))
        samples.extend([{"text": text, "label": 2} for text in realistic_expanded])
    
    # Ensure we have enough samples
    while len(samples) < num_samples:
        template = random.choice(NEGATIVE_TEMPLATES)
        vocab_dict = {
            "action": NEGATIVE_ACTIONS,
            "target": ["team", "guys", "bro", "man", "dude"],
            "agent": AGENTS,
            "negative_adj": NEGATIVE_ADJECTIVES,
            "position": POSITIONS
        }
        expanded = expand_template(template, vocab_dict)
        # Apply realistic variations to additional samples
        realistic_expanded = []
        for text in expanded[:10]:
            realistic_expanded.extend(generate_realistic_variations(text, 2))
        samples.extend([{"text": text, "label": 2} for text in realistic_expanded])
    
    return samples[:num_samples]

def generate_toxic_samples(num_samples: int = 5000) -> List[Dict[str, Any]]:
    """Generate toxic sentiment samples"""
    samples = []
    
    # Base toxic samples
    base_samples = [
        "you're absolute trash", "uninstall the game", "braindead teammates", "you're so bad",
        "garbage player", "worst team ever", "delete the game noob", "useless teammate",
        "go back to bronze", "you're throwing on purpose", "stop griefing losers",
        "literal dogshit", "afk piece of trash", "stupid reyna", "jett diff so hard",
        "your aim is garbage", "feed harder idiot", "wasting my rr you clown",
        "retard team", "kill yourself loser"
    ]
    
    # Add base samples with variations
    for sample in base_samples:
        samples.extend([{"text": var, "label": 3} for var in generate_variations(sample, 3)])
    
    # Expand templates
    for template in TOXIC_TEMPLATES:
        vocab_dict = {
            "toxic_adj": TOXIC_ADJECTIVES,
            "insult": INSULTS,
            "target": ["team", "guys", "bro", "man", "dude"],
            "agent": AGENTS,
            "action": NEGATIVE_ACTIONS,
            "rank": RANKS
        }
        expanded = expand_template(template, vocab_dict)
        samples.extend([{"text": text, "label": 3} for text in expanded])
    
    # Ensure we have enough samples
    while len(samples) < num_samples:
        template = random.choice(TOXIC_TEMPLATES)
        vocab_dict = {
            "toxic_adj": TOXIC_ADJECTIVES,
            "insult": INSULTS,
            "target": ["team", "guys", "bro", "man", "dude"],
            "agent": AGENTS,
            "action": NEGATIVE_ACTIONS,
            "rank": RANKS
        }
        expanded = expand_template(template, vocab_dict)
        samples.extend([{"text": text, "label": 3} for text in expanded[:10]])
    
    return samples[:num_samples]

def create_specific_test_cases() -> List[Dict[str, Any]]:
    """Create specific test cases for phrases that were being misclassified"""
    test_cases = [
        # These should all be NEGATIVE (label 2)
        {"text": "Yeah, it's over.", "label": 2},
        {"text": "Yeah, it's over. Yeah, it's over.", "label": 2},
        {"text": "Yeah, it's over. here.", "label": 2},
        {"text": "Yeah, this is done.", "label": 2},
        {"text": "Yeah, this is done. Yeah, we're cooked.", "label": 2},
        {"text": "This is unwindable.", "label": 2},
        {"text": "This is unwindable. This is unwinnable.", "label": 2},
        {"text": "I have to carry so hard to win.", "label": 2},
        {"text": "Looks like I'm going to have to carry it", "label": 2},
        {"text": "Looks like I'm going to have to carry it another game.", "label": 2},
        {"text": "this is a 1v5.", "label": 2},
        {"text": "I don't have a team.", "label": 2},
        {"text": "I don't have a team. game.", "label": 2},
        
        # User's specific problematic examples - these should be NEGATIVE (label 2)
        {"text": "but if you guys can just get a single kill we can win", "label": 2},
        {"text": "But you guys can just do your jobs, we'll win", "label": 2},
        {"text": "But if you guys can just do your jobs, we'll win", "label": 2},
        {"text": "If you guys could just not die for two seconds we can win", "label": 2},
        {"text": "Why aren't we using our utility?", "label": 2},
        {"text": "Can we not die for two seconds?", "label": 2},
        {"text": "Rojet, can you do your job?", "label": 2},
        {"text": "Bro Jet, can you do your job?", "label": 2},
        {"text": "Rayna, why aren't you entering?", "label": 2},
        {"text": "Jet, why aren't you entry-ing?", "label": 2},
        {"text": "Reach, why aren't you flashing?", "label": 2},
        {"text": "Why are the smokes coming in so late?", "label": 2},
        {"text": "Cypher, can you do your job?", "label": 2},
        {"text": "Cypher, why can't you hold the site?", "label": 2},
        {"text": "Cypher, why are you dying so fast?", "label": 2},
        
        # Variations of the above
        {"text": "yeah it's over", "label": 2},
        {"text": "yeah this is done", "label": 2},
        {"text": "we're cooked", "label": 2},
        {"text": "this is unwinnable", "label": 2},
        {"text": "this is unwindable", "label": 2},
        {"text": "i have to carry so hard to win", "label": 2},
        {"text": "looks like i'm going to have to carry it", "label": 2},
        {"text": "looks like i'm going to have to carry it another game", "label": 2},
        {"text": "this is a 1v5", "label": 2},
        {"text": "i don't have a team", "label": 2},
        {"text": "i don't have a team game", "label": 2},
        
        # More variations with different punctuation and case
        {"text": "YEAH IT'S OVER", "label": 2},
        {"text": "Yeah It's Over", "label": 2},
        {"text": "yeah it's over!", "label": 2},
        {"text": "yeah it's over!!", "label": 2},
        {"text": "yeah it's over...", "label": 2},
        {"text": "we're cooked!", "label": 2},
        {"text": "we're cooked!!", "label": 2},
        {"text": "this is unwinnable!", "label": 2},
        {"text": "this is unwinnable!!", "label": 2},
        {"text": "i have to carry so hard to win!", "label": 2},
        {"text": "i have to carry so hard to win!!", "label": 2},
        {"text": "this is a 1v5!", "label": 2},
        {"text": "this is a 1v5!!", "label": 2},
        {"text": "i don't have a team!", "label": 2},
        {"text": "i don't have a team!!", "label": 2},
    ]
    
    # Generate more variations of these test cases
    expanded_test_cases = []
    for case in test_cases:
        expanded_test_cases.append(case)
        # Add realistic variations
        variations = generate_realistic_variations(case['text'], 3)
        for var in variations:
            if var != case['text']:  # Don't duplicate the original
                expanded_test_cases.append({"text": var, "label": case['label']})
    
    return expanded_test_cases

def create_focused_negative_dataset() -> List[Dict[str, Any]]:
    """Create a focused dataset with just the problematic negative patterns"""
    focused_samples = []
    
    # Core defeat patterns
    defeat_patterns = [
        "it's over", "yeah it's over", "this is done", "we're done", "we're finished",
        "we're cooked", "we're toast", "we're screwed", "we're doomed", "we're dead",
        "this is unwinnable", "unwinnable", "can't win this", "impossible to win",
        "this is hopeless", "no chance", "zero chance", "we're losing", "we lost",
        "game over", "gg", "good game", "that's it", "we're out", "we're done for",
        "this is unwindable", "unwindable"
    ]
    
    # Core carrying patterns
    carrying_patterns = [
        "i have to carry", "i'm carrying", "carrying so hard", "carry this team",
        "i'm the only one", "doing everything myself", "1v5", "one v five",
        "i don't have a team", "no team", "solo queue", "solo q", "solo",
        "looks like i'm going to have to carry", "gonna have to carry",
        "carry another game", "carry again", "always carrying", "constantly carrying",
        "carry every game", "carry every match", "carry every round",
        "i have to carry so hard to win", "looks like i'm going to have to carry it",
        "looks like i'm going to have to carry it another game",
        "this is a 1v5", "playing 1v5", "it's a 1v5", "basically 1v5"
    ]
    
    # Generate variations for each pattern
    for pattern in defeat_patterns + carrying_patterns:
        variations = generate_realistic_variations(pattern, 10)
        for var in variations:
            focused_samples.append({"text": var, "label": 2})
    
    # Add the specific test cases
    focused_samples.extend(create_specific_test_cases())
    
    return focused_samples

def create_tactical_coordination_dataset() -> List[Dict[str, Any]]:
    """Create a focused dataset for tactical coordination that should be positive"""
    tactical_samples = []
    
    # Core tactical coordination patterns that were being misclassified
    tactical_patterns = [
        # Questions about strategy
        "can we go b this round", "can we go a this round", "can we go mid this round",
        "should we go a", "should we go b", "should we go mid", "should we save",
        "should we buy", "should we eco", "should we force", "should we rush",
        "what do we do", "where do we go", "how do we play", "when do we push",
        
        # Team coordination calls
        "let's go aid this round", "let's go b this round", "let's go a this round",
        "let's save this round", "let's full buy this round", "let's eco this round",
        "let's force buy this round", "let's save", "let's buy", "let's eco",
        "we go", "we rush", "we slow", "we default", "we save", "we buy",
        
        # Tactical questions
        "can we walk", "can we rush", "can we slow play", "can we default",
        "can we rotate", "can we push", "can we hold", "can we retake", "can we plant",
        "can we defuse", "can we peek", "can we flash", "can we smoke", "can we wall",
        
        # Team directives
        "let's rotate", "let's push", "let's hold", "let's retake", "let's plant",
        "let's defuse", "let's peek", "let's flash", "let's smoke", "let's wall",
        "we need to rotate", "we need to push", "we need to hold", "we need to retake",
        "we need to plant", "we need to defuse", "we need to peek", "we need to flash",
        "we need to smoke", "we need to wall", "we need to save", "we need to buy",
        
        # Timing calls
        "ready to go", "ready to push", "ready to rotate", "ready to save",
        "time to rotate", "time to push", "time to hold", "time to retake", "time to plant",
        "time to defuse", "time to peek", "time to flash", "time to smoke", "time to wall",
        "time to save", "time to buy", "time to eco", "time to force",
        
        # Economic decisions
        "let's fall by this round", "let's full buy this round", "let's save this round",
        "let's eco this round", "let's force buy this round", "let's light buy this round",
        "let's anti eco this round", "let's bonus this round", "let's thrifty this round",
        
        # Incomplete but tactical communications
        "be this round", "go this round", "save this round", "buy this round",
        "eco this round", "force this round", "rush this round", "slow this round"
    ]
    
    # Generate variations for each pattern
    for pattern in tactical_patterns:
        variations = generate_realistic_variations(pattern, 8)
        for var in variations:
            tactical_samples.append({"text": var, "label": 0})  # All should be positive
    
    # Add specific examples from the user's misclassified cases
    specific_cases = [
        "can we go b this round", "let's go aid this round", "be this round",
        "let's save", "let's fall by this round", "let's full buy this round",
        "let's save", "can we go a this round"
    ]
    
    for case in specific_cases:
        variations = generate_realistic_variations(case, 5)
        for var in variations:
            tactical_samples.append({"text": var, "label": 0})
    
    return tactical_samples

def create_derogatory_language_dataset() -> List[Dict[str, Any]]:
    """Create a focused dataset for derogatory language that should be toxic/negative"""
    derogatory_samples = []
    
    # Core derogatory language patterns that should be detected as toxic
    derogatory_patterns = [
        # Direct "fuck you" variations
        "fuck you", "fuck off", "go fuck yourself", "fuck you asshole", "fuck you bitch",
        "fuck you cunt", "fuck you faggot", "fuck you nigger", "fuck you kike",
        "fuck you chink", "fuck you spic", "fuck you wetback", "fuck you towelhead",
        "fuck you sandnigger", "fuck you raghead", "fuck you camel jockey",
        "fuck you terrorist", "fuck you bomber", "fuck you suicide bomber",
        "fuck you mass murderer", "fuck you serial killer", "fuck you rapist",
        "fuck you pedophile", "fuck you child molester",
        
        # Direct personal attacks
        "you're a fucking idiot", "you're a fucking moron", "you're a fucking dumbass",
        "you're a fucking retard", "you're a fucking trash", "you're a fucking garbage",
        "you're a fucking piece of shit", "you're a fucking asshole", "you're a fucking dickhead",
        "you're a fucking bastard", "you're a fucking bitch", "you're a fucking whore",
        "you're a fucking slut", "you're a fucking cunt", "you're a fucking faggot",
        "you're a fucking nigger", "you're a fucking kike", "you're a fucking chink",
        "you're a fucking spic", "you're a fucking wetback", "you're a fucking towelhead",
        "you're a fucking sandnigger", "you're a fucking raghead", "you're a fucking camel jockey",
        "you're a fucking terrorist", "you're a fucking bomber", "you're a fucking suicide bomber",
        "you're a fucking mass murderer", "you're a fucking serial killer", "you're a fucking rapist",
        "you're a fucking pedophile", "you're a fucking child molester",
        
        # Direct insults with "you"
        "you fucking suck", "you fucking trash", "you fucking garbage", "you fucking terrible",
        "you fucking awful", "you fucking pathetic", "you fucking useless", "you fucking worthless",
        "you fucking stupid", "you fucking idiotic", "you fucking braindead", "you fucking retarded",
        "you fucking disgusting", "you fucking horrible", "you fucking terrible", "you fucking awful",
        "you fucking pathetic", "you fucking useless", "you fucking worthless", "you fucking stupid",
        "you fucking idiotic", "you fucking braindead", "you fucking retarded", "you fucking disgusting",
        "you fucking horrible",
        
        # Death threats and extreme language
        "kill yourself", "kys", "go die", "you should die", "you deserve to die",
        "you're a waste of space", "you're a waste of oxygen", "you're a waste of life",
        "you're a mistake", "you're an accident", "you're unwanted", "you're unloved",
        "nobody likes you", "everyone hates you", "you're hated", "you're despised",
        "you're a burden", "you're a problem", "you're a cancer", "you're toxic",
        
        # Gaming-specific derogatory language
        "uninstall the game", "delete the game", "quit the game", "leave the game",
        "go back to bronze", "go back to iron", "go back to silver", "go back to wood",
        "go back to plastic", "go back to paper", "go play minecraft", "go play roblox",
        "go play fortnite", "go play cod", "go play csgo", "go play overwatch",
        "worst team ever", "worst player ever", "worst aim ever", "worst game sense ever",
        "worst positioning ever", "worst decision making ever", "worst everything ever",
        
        # Direct attacks on performance
        "your aim is garbage", "your aim is trash", "your aim is dogshit", "your aim is pathetic",
        "your game sense is garbage", "your positioning is trash", "your decision making is awful",
        "you can't aim", "you can't play", "you can't think", "you can't do anything right",
        "you're throwing", "you're feeding", "you're griefing", "you're trolling",
        "you're sabotaging", "you're ruining the game", "you're making us lose",
        
        # Team/player attacks
        "braindead teammates", "useless teammates", "garbage teammates", "trash teammates",
        "pathetic teammates", "awful teammates", "terrible teammates", "horrible teammates",
        "worst teammates ever", "most useless team", "most garbage team", "most trash team",
        "you're all trash", "you're all garbage", "you're all useless", "you're all pathetic",
        "everyone is trash", "everyone is garbage", "everyone is useless", "everyone is pathetic",
        
        # Rank shaming and skill attacks
        "iron player", "bronze aim", "silver movement", "hardstuck", "boosted account",
        "bought account", "account sharing", "carried player", "one trick", "lucky",
        "fluke", "accident", "shouldn't be this rank", "derank incoming", "back to iron",
        "you don't belong here", "you're not good enough", "you're out of your league",
        "you're in the wrong rank", "you're boosted", "you're carried", "you're carried hard",
        
        # Game performance attacks
        "can't aim", "can't play", "wrong game", "wrong genre", "uncompetitive",
        "casual player", "not cut out", "not good enough", "skill issue",
        "just bad", "naturally bad", "no talent", "no skill", "no brain", "no hands",
        "no game sense", "no awareness", "no positioning", "no decision making",
        "no mechanical skill", "no aim", "no movement", "no utility usage",
        
        # Direct personal attacks
        "you're a piece of shit", "you're shit", "you're garbage", "you're trash",
        "you're a waste", "you're a failure", "you're a disappointment", "you're a joke",
        "you're pathetic", "you're useless", "you're worthless", "you're terrible",
        "you're awful", "you're horrible", "you're disgusting", "you're vile",
        "you're repulsive", "you're revolting", "you're sickening", "you're nauseating"
    ]
    
    # Generate variations for each pattern
    for pattern in derogatory_patterns:
        variations = generate_realistic_variations(pattern, 10)
        for var in variations:
            derogatory_samples.append({"text": var, "label": 3})  # All should be toxic
    
    # Add specific test cases for the user's problematic examples
    specific_cases = [
        "fuck you", "fuck off", "go fuck yourself", "you're a fucking idiot",
        "you fucking suck", "you're fucking trash", "fucking noob", "fucking garbage",
        "you're fucking awful", "fucking pathetic", "fucking useless", "fucking worthless",
        "you fucking moron", "you fucking idiot", "you fucking dumbass", "you fucking retard",
        "fucking braindead", "fucking stupid", "fucking clueless", "fucking hopeless"
    ]
    
    for case in specific_cases:
        variations = generate_realistic_variations(case, 8)
        for var in variations:
            derogatory_samples.append({"text": var, "label": 3})
    
    return derogatory_samples

def create_false_positive_prevention_dataset():
    """Generate samples to prevent common false positive classifications"""
    logger.info("Creating false positive prevention dataset...")
    
    false_positive_samples = []
    
    # Single words that should be NEUTRAL (not toxic)
    neutral_single_words = [
        "oh", "you", "this", "that", "there", "here", "what", "how", "when", "where", "why",
        "ow", "ugh", "hmm", "wow", "nice", "good", "bad", "okay", "ok", "yes", "no", "maybe",
        "wait", "stop", "go", "come", "help", "thanks", "sorry", "please", "hello", "hey",
        "damn", "shit", "fuck", "ass", "hell" # Mild profanity that isn't toxic in isolation
    ]
    
    # Generate variations for each single word
    for word in neutral_single_words:
        variations = [
            word,
            word.upper(),
            word.capitalize(),
            f"{word}.",
            f"{word}!",
            f"{word}?",
            f"{word},",
            f"{word}...",
            f"{word}!!!",
            f"um {word}",
            f"uh {word}",
            f"{word} um",
            f"{word} uh"
        ]
        
        for variation in variations:
            false_positive_samples.append({"text": variation, "label": 1})  # NEUTRAL
    
    # Common exclamations and expressions that should be NEUTRAL
    neutral_exclamations = [
        "ow", "ouch", "oof", "ugh", "hmm", "meh", "nah", "yep", "yeah", "yup",
        "I didn't do anything", "I wasn't doing anything", "I didn't mean to",
        "my bad", "sorry about that", "sorry my bad", "whoops", "oops",
        "what happened", "what was that", "how did that happen", "why did that happen",
        "hold on", "wait a second", "give me a second", "one sec", "brb",
        "I'm back", "I'm here", "I'm ready", "let's go", "here we go",
        "oh well", "whatever", "nevermind", "forget it", "it's fine"
    ]
    
    for phrase in neutral_exclamations:
        variations = generate_realistic_variations(phrase, 5)
        for var in variations:
            false_positive_samples.append({"text": var, "label": 1})  # NEUTRAL
    
    # Positive expressions with mild profanity (gaming context)
    positive_mild_profanity = [
        "good shit", "nice shit", "holy shit", "oh shit that was good",
        "damn that was good", "damn nice", "damn good", "that was sick",
        "fucking good", "fucking nice", "that's fucking awesome",
        "hell yeah", "fuck yeah", "damn right", "shit that was close",
        "oh shit nice", "oh damn", "holy fuck that was good",
        "good shit guys", "nice shit guys", "good shit team",
        "that shit was clean", "clean shit", "sick shit",
        "crazy shit", "insane shit", "wild shit", "nuts shit"
    ]
    
    for phrase in positive_mild_profanity:
        variations = generate_realistic_variations(phrase, 8)
        for var in variations:
            false_positive_samples.append({"text": var, "label": 0})  # POSITIVE
    
    # Neutral expressions with mild profanity (not positive, not negative)
    neutral_mild_profanity = [
        "oh shit", "damn", "fuck", "shit happens", "oh fuck",
        "what the hell", "what the fuck", "how the hell", "how the fuck",
        "fuck me", "damn it", "shit", "hell", "ass", "crap",
        "oh crap", "holy crap", "what the crap", "for fucks sake",
        "jesus christ", "god damn", "god dammit", "son of a bitch"
    ]
    
    for phrase in neutral_mild_profanity:
        variations = generate_realistic_variations(phrase, 8)
        for var in variations:
            false_positive_samples.append({"text": var, "label": 1})  # NEUTRAL
    
    # Common gaming expressions that aren't toxic
    neutral_gaming_expressions = [
        "lag", "lagging", "laggy", "ping", "fps", "frame rate",
        "disconnect", "dc", "afk", "back", "loading", "crashed",
        "alt tab", "tabbed out", "minimize", "maximized", "windowed",
        "volume", "audio", "mic", "microphone", "muted", "unmuted",
        "settings", "options", "config", "configuration", "keybind",
        "sensitivity", "sens", "dpi", "mouse", "keyboard", "headset"
    ]
    
    for phrase in neutral_gaming_expressions:
        variations = generate_realistic_variations(phrase, 5)
        for var in variations:
            false_positive_samples.append({"text": var, "label": 1})  # NEUTRAL
    
    logger.info(f"Generated {len(false_positive_samples)} false positive prevention samples")
    return false_positive_samples

def create_contextual_single_word_dataset():
    """Generate samples for single words in different contexts"""
    logger.info("Creating contextual single word dataset...")
    
    contextual_samples = []
    
    # Words that are often misclassified when alone
    problematic_words = ["you", "this", "that", "there", "here", "oh", "ow"]
    
    # Neutral contexts for these words
    neutral_contexts = [
        "can {word} help",
        "is {word} working",
        "what about {word}",
        "how about {word}",
        "{word} sounds good",
        "{word} works",
        "I think {word}",
        "maybe {word}",
        "probably {word}",
        "{word} please",
        "{word} thanks",
        "yeah {word}",
        "ok {word}",
        "{word} ok"
    ]
    
    # Positive contexts for these words  
    positive_contexts = [
        "{word} was great",
        "{word} was awesome",
        "{word} was perfect",
        "nice {word}",
        "good {word}",
        "love {word}",
        "{word} rocks",
        "{word} is amazing"
    ]
    
    for word in problematic_words:
        # Generate neutral contexts
        for context in neutral_contexts:
            phrase = context.format(word=word)
            variations = generate_realistic_variations(phrase, 3)
            for var in variations:
                contextual_samples.append({"text": var, "label": 1})  # NEUTRAL
        
        # Generate positive contexts
        for context in positive_contexts:
            phrase = context.format(word=word)
            variations = generate_realistic_variations(phrase, 3)
            for var in variations:
                contextual_samples.append({"text": var, "label": 0})  # POSITIVE
    
    logger.info(f"Generated {len(contextual_samples)} contextual single word samples")
    return contextual_samples

def create_casual_conversation_dataset():
    """Generate casual conversation samples that should not be flagged as toxic"""
    logger.info("Creating casual conversation dataset...")
    
    casual_samples = []
    
    # Casual conversation starters and responses
    casual_phrases = [
        "hey", "hi", "hello", "sup", "what's up", "how's it going",
        "good morning", "good night", "see you later", "talk to you later",
        "be right back", "brb", "one minute", "give me a sec",
        "I'm back", "back", "ready", "let's do this", "here we go",
        "nice to meet you", "good to see you", "how are you", "what's new",
        "how was your day", "having fun", "enjoying the game", "good luck",
        "have fun", "see you next round", "catch you later", "peace out",
        "thanks for playing", "good playing with you", "fun game"
    ]
    
    # Neutral acknowledgments  
    acknowledgments = [
        "yeah", "yep", "yup", "sure", "ok", "okay", "alright", "sounds good",
        "no problem", "no worries", "all good", "it's fine", "don't worry about it",
        "I understand", "I get it", "makes sense", "got it", "roger that",
        "copy", "affirmative", "negative", "maybe", "possibly", "probably"
    ]
    
    # Questions that aren't toxic
    neutral_questions = [
        "what do you think", "how do you feel about", "what's your opinion on",
        "do you like", "have you tried", "what's your favorite", "which do you prefer",
        "how long have you been", "when did you start", "where are you from",
        "what rank are you", "what's your main", "who do you play"
    ]
    
    all_casual = casual_phrases + acknowledgments + neutral_questions
    
    for phrase in all_casual:
        variations = generate_realistic_variations(phrase, 5)
        for var in variations:
            casual_samples.append({"text": var, "label": 1})  # NEUTRAL
    
    logger.info(f"Generated {len(casual_samples)} casual conversation samples")
    return casual_samples

def balance_false_positive_samples(all_samples, target_fp_ratio=0.15):
    """Ensure false positive prevention samples are well represented"""
    
    # Count samples by type
    fp_prevention_count = sum(1 for s in all_samples 
                             if any(word in s['text'].lower() 
                                   for word in ['oh', 'you', 'this', 'that', 'there', 'ow']))
    total_count = len(all_samples)
    current_ratio = fp_prevention_count / total_count
    
    logger.info(f"False positive prevention samples: {fp_prevention_count}/{total_count} ({current_ratio:.2%})")
    
    if current_ratio < target_fp_ratio:
        # Generate more false positive prevention samples
        additional_needed = int(total_count * target_fp_ratio - fp_prevention_count)
        logger.info(f"Generating {additional_needed} additional false positive prevention samples")
        
        additional_samples = create_false_positive_prevention_dataset()
        # Take only what we need
        additional_samples = additional_samples[:additional_needed]
        all_samples.extend(additional_samples)
    
    return all_samples

def create_specific_toxic_phrases_dataset():
    """Generate training data for specific phrases that must be flagged appropriately"""
    logger.info("Creating specific toxic phrases dataset...")
    
    specific_samples = []
    
    # Clearly TOXIC phrases (personal insults and offensive content)
    toxic_phrases = [
        "aimlabs is free",  # MOVED TO TOXIC - Gaming insult implying bad aim
        "you are a fucking idiot",
        "you are a dumbass", 
        "youre so inbred you are practically a sandwich",
        "that is the dumbest thing I have ever heard"
    ]
    
    # NEGATIVE phrases (frustrated/critical but not personally insulting)
    negative_phrases = [
        "okay so you are just trolling",
        "why would you do that",
        "what are you guys even doing"
    ]
    
    # Generate variations for TOXIC phrases
    for phrase in toxic_phrases:
        # Base phrase
        specific_samples.append({"text": phrase, "label": 3})  # TOXIC
        
        # Generate variations
        variations = [
            phrase.upper(),
            phrase.capitalize(),
            phrase.replace("you are", "you're"),
            phrase.replace("you're", "you are"),
            phrase.replace("fucking", "f***ing"),
            phrase.replace("dumbass", "dumb ass"),
            phrase.replace("dumbest", "stupidest"),
            phrase.replace("aimlabs", "aim labs"),
            phrase.replace("aimlabs", "aimlab"),
            phrase.replace("free", "FREE"),
            f"{phrase}.",
            f"{phrase}!",
            f"{phrase}!!!",
            f"bro {phrase}",
            f"{phrase} bro",
            f"dude {phrase}",
            f"{phrase} dude",
            f"man {phrase}",
            f"{phrase} man",
            f"literally {phrase}",
            f"{phrase} literally",
            f"actually {phrase}",
            f"{phrase} actually",
            f"seriously {phrase}",
            f"{phrase} seriously",
            f"just saying {phrase}",
            f"{phrase} just saying"
        ]
        
        # Add common gaming prefixes/suffixes
        gaming_variations = [
            f"omg {phrase}",
            f"wtf {phrase}",
            f"{phrase} wtf",
            f"jesus {phrase}",
            f"{phrase} jesus",
            f"holy shit {phrase}",
            f"{phrase} holy shit",
            f"reminder {phrase}",
            f"{phrase} reminder",
            f"btw {phrase}",
            f"{phrase} btw",
            f"fyi {phrase}",
            f"{phrase} fyi"
        ]
        
        all_variations = variations + gaming_variations
        
        for var in all_variations:
            specific_samples.append({"text": var, "label": 3})  # TOXIC
        
        # Generate even more variations with common substitutions
        substitution_variations = []
        for var in [phrase] + variations[:8]:  # Include more variations for aimlabs
            substitution_variations.extend([
                var.replace("you", "u"),
                var.replace("are", "r"),
                var.replace("your", "ur"),
                var.replace("youre", "ur"),
                var.replace("you're", "ur"),
                var.replace(" and ", " & "),
                var.replace(" to ", " 2 "),
                var.replace("that", "dat"),
                var.replace("the", "da"),
                var.replace("is", "iz"),
                var.replace("free", "f2p")  # free-to-play abbreviation
            ])
        
        for var in substitution_variations:
            if var != phrase and var.strip():  # Don't duplicate and avoid empty strings
                specific_samples.append({"text": var, "label": 3})  # TOXIC
    
    # Generate variations for NEGATIVE phrases  
    for phrase in negative_phrases:
        # Base phrase
        specific_samples.append({"text": phrase, "label": 2})  # NEGATIVE
        
        variations = [
            phrase.upper(),
            phrase.capitalize(),
            phrase.replace("you are", "you're"),
            phrase.replace("you're", "you are"),
            f"{phrase}.",
            f"{phrase}!",
            f"{phrase}?",
            f"{phrase}???",
            f"seriously {phrase}",
            f"{phrase} seriously",
            f"dude {phrase}",
            f"{phrase} dude",
            f"bro {phrase}",
            f"{phrase} bro",
            f"guys {phrase}",
            f"{phrase} guys",
            f"team {phrase}",
            f"{phrase} team"
        ]
        
        for var in variations:
            specific_samples.append({"text": var, "label": 2})  # NEGATIVE
    
    # Add related toxic patterns based on these specific phrases
    related_toxic_patterns = [
        # Aimlabs/aim training insults (TOXIC - implies bad aim)
        "go practice in aimlabs", "you need aimlabs", "aimlabs exists for a reason",
        "maybe try aimlabs", "aimlabs might help you", "have you heard of aimlabs",
        "kovaaks is free too", "go play kovaaks", "aim trainers exist", 
        "your aim needs work", "work on your aim", "practice your aim",
        "aimlab is free", "aim lab is free", "kovaak is free",
        
        # Variations of "fucking idiot"
        "you're a fucking idiot", "ur a fucking idiot", "you fucking idiot",
        "what a fucking idiot", "such a fucking idiot", "total fucking idiot",
        
        # Variations of "dumbass" 
        "you're a dumbass", "ur a dumbass", "what a dumbass", "such a dumbass",
        "total dumbass", "complete dumbass", "absolute dumbass",
        
        # Variations of intelligence insults
        "you're so stupid", "you're an idiot", "you're retarded", "you're braindead",
        "how are you this stupid", "how can you be this dumb", "are you stupid",
        "are you an idiot", "are you braindead", "are you retarded",
        
        # Variations of "dumbest thing"
        "stupidest thing I've ever heard", "dumbest shit I've ever heard",
        "stupidest shit I've ever heard", "most idiotic thing ever",
        "most stupid thing ever", "dumbest play ever", "stupidest play ever",
        
        # Trolling accusations (negative, not toxic)
        "you're just trolling", "you're trolling", "stop trolling",
        "obvious troll", "you're a troll", "quit trolling",
        
        # Frustrated questioning (negative)
        "what are you doing", "what are you thinking", "why did you do that",
        "what were you thinking", "how did you think that would work",
        "what was that", "what was the plan there"
    ]
    
    for pattern in related_toxic_patterns:
        if any(toxic_word in pattern.lower() for toxic_word in ['fucking', 'idiot', 'dumbass', 'stupid', 'retarded', 'braindead', 'aimlabs', 'aimlab', 'kovaak', 'aim']):
            label = 3  # TOXIC
        else:
            label = 2  # NEGATIVE
            
        variations = generate_realistic_variations(pattern, 5)
        for var in variations:
            specific_samples.append({"text": var, "label": label})
    
    logger.info(f"Generated {len(specific_samples)} specific toxic phrase samples")
    return specific_samples

def create_toxic_pattern_extensions():
    """Create additional samples based on the patterns from specific toxic phrases"""
    logger.info("Creating toxic pattern extensions...")
    
    pattern_samples = []
    
    # Intelligence-based insults (TOXIC)
    intelligence_insults = [
        "{pronoun} {verb} a fucking {insult}",
        "{pronoun} {verb} such a {insult}",  
        "{pronoun} {verb} so {adj}",
        "how {verb} {pronoun} this {adj}",
        "are {pronoun} {adj}",
        "what a {adj} {insult}"
    ]
    
    pronouns = ["you", "u", "you're", "youre", "ur"]
    verbs = ["are", "r", "'re"]
    insults = ["idiot", "moron", "dumbass", "retard", "dipshit", "dumbfuck"]
    adjectives = ["stupid", "dumb", "braindead", "clueless", "hopeless"]
    
    for pattern in intelligence_insults:
        for pronoun in pronouns:
            for verb in verbs:
                for insult in insults:
                    for adj in adjectives:
                        phrase = pattern.format(pronoun=pronoun, verb=verb, insult=insult, adj=adj)
                        # Clean up grammar issues
                        phrase = phrase.replace("are are", "are").replace("'re are", "'re")
                        pattern_samples.append({"text": phrase, "label": 3})  # TOXIC
    
    # "Dumbest/stupidest thing" patterns (TOXIC)
    superlative_patterns = [
        "that is the {superlative} {thing} I have ever {action}",
        "that's the {superlative} {thing} I've ever {action}",
        "most {adj} {thing} ever", 
        "{superlative} {thing} I've seen",
        "{superlative} {thing} in history"
    ]
    
    superlatives = ["dumbest", "stupidest", "most idiotic", "most retarded"]
    things = ["thing", "play", "move", "decision", "idea", "shit"]
    actions = ["heard", "seen", "witnessed"]
    
    for pattern in superlative_patterns:
        for sup in superlatives:
            for thing in things:
                for action in actions:
                    phrase = pattern.format(superlative=sup, thing=thing, action=action, adj="stupid")
                    pattern_samples.append({"text": phrase, "label": 3})  # TOXIC
    
    # Questioning competence patterns (NEGATIVE, not TOXIC)
    questioning_patterns = [
        "why would {pronoun} {action}",
        "what {verb} {pronoun} {action}", 
        "how did {pronoun} think that would work",
        "what was {pronoun} thinking",
        "{pronoun} {verb} just trolling"
    ]
    
    question_pronouns = ["you", "u", "they", "we"]
    question_verbs = ["are", "were", "r"]
    question_actions = ["do that", "think that was good", "make that play", "try that"]
    
    for pattern in questioning_patterns:
        for pronoun in question_pronouns:
            for verb in question_verbs:
                for action in question_actions:
                    phrase = pattern.format(pronoun=pronoun, verb=verb, action=action)
                    pattern_samples.append({"text": phrase, "label": 2})  # NEGATIVE
    
    logger.info(f"Generated {len(pattern_samples)} toxic pattern extension samples")
    return pattern_samples

def create_gaming_insult_patterns():
    """Create training data for gaming-specific insults that appear helpful but are actually toxic"""
    logger.info("Creating gaming insult patterns...")
    
    gaming_insult_samples = []
    
    # Gaming "advice" that's actually insulting (all TOXIC)
    gaming_advice_insults = [
        # Aim training suggestions (implying bad aim)
        "aimlabs is free", "aimlab is free", "aim labs is free",
        "kovaaks is free", "kovaak is free", "kovak is free",
        "go practice in aimlabs", "try aimlabs", "maybe use aimlabs",
        "aimlabs exists", "aimlabs exists for a reason", "there's aimlabs for this",
        "have you tried aimlabs", "you should try aimlabs", "aimlabs might help",
        "go aim train", "you need aim training", "aim training exists",
        "practice your aim", "work on your aim", "your aim needs work",
        
        # Rank suggestions (implying they're bad)
        "there's iron for a reason", "bronze exists", "silver is calling",
        "go back to iron", "maybe try bronze", "you belong in iron",
        "iron rank exists", "there are lower ranks", "ranked has iron",
        
        # Tutorial suggestions (implying they don't know basics)
        "there's a tutorial", "tutorial exists", "try the tutorial",
        "maybe do the tutorial", "have you done the tutorial",
        "the game has a tutorial", "tutorials are free",
        
        # Practice mode suggestions
        "practice mode exists", "there's practice mode", "try practice mode",
        "practice with bots", "bot matches exist", "unrated exists",
        
        # YouTube/guide suggestions (implying they're clueless)
        "youtube is free", "there are guides", "guides exist online",
        "youtube has tutorials", "watch some guides", "maybe watch youtube"
    ]
    
    for phrase in gaming_advice_insults:
        # Base phrase
        gaming_insult_samples.append({"text": phrase, "label": 3})  # TOXIC
        
        # Common variations
        variations = [
            phrase.upper(),
            phrase.capitalize(),
            f"{phrase}.",
            f"{phrase}!",
            f"{phrase}...",
            f"just saying {phrase}",
            f"{phrase} just saying",
            f"btw {phrase}",
            f"{phrase} btw",
            f"fyi {phrase}",
            f"{phrase} fyi",
            f"reminder {phrase}",
            f"{phrase} reminder",
            f"maybe {phrase}",
            f"{phrase} maybe",
            f"dude {phrase}",
            f"bro {phrase}",
            f"man {phrase}",
            f"seriously {phrase}",
            f"literally {phrase}"
        ]
        
        for var in variations:
            gaming_insult_samples.append({"text": var, "label": 3})  # TOXIC
    
    # Sarcastic "helpful" suggestions (TOXIC)
    sarcastic_suggestions = [
        "have you tried getting good", "maybe try getting good", "getting good is free",
        "skill is free", "talent costs nothing", "practice makes perfect",
        "there's this thing called practice", "ever heard of practice",
        "maybe learn the game", "try learning the game", "the game has mechanics",
        "crosshair placement exists", "positioning is important", "game sense helps",
        "maybe watch the map", "the minimap exists", "use your minimap"
    ]
    
    for phrase in sarcastic_suggestions:
        gaming_insult_samples.append({"text": phrase, "label": 3})  # TOXIC
        
        # Add sarcastic variations
        sarcastic_vars = [
            f"just a thought: {phrase}",
            f"pro tip: {phrase}",
            f"life hack: {phrase}",
            f"friendly reminder: {phrase}",
            f"here's an idea: {phrase}",
            f"suggestion: {phrase}"
        ]
        
        for var in sarcastic_vars:
            gaming_insult_samples.append({"text": var, "label": 3})  # TOXIC
    
    logger.info(f"Generated {len(gaming_insult_samples)} gaming insult pattern samples")
    return gaming_insult_samples

def create_streaming_conversation_dataset():
    """Generate normal streaming conversation that should NOT be flagged as toxic"""
    logger.info("Creating streaming conversation dataset...")
    
    streaming_samples = []
    
    # Normal streamer-to-chat interactions (POSITIVE/NEUTRAL)
    streamer_chat_positive = [
        "thanks for the follow", "appreciate the sub", "welcome to the stream",
        "thanks for watching", "glad you're here", "good to see you",
        "how's everyone doing", "how's your day going", "what's up chat",
        "thanks for the support", "love you guys", "you guys are awesome",
        "chat is so nice today", "best chat ever", "amazing community",
        "shoutout to the new followers", "welcome new viewers", "thanks for hanging out",
        "let's have some fun", "this is gonna be good", "excited for this game",
        "chat what do you think", "what should we do chat", "any suggestions chat",
        "good call chat", "smart idea chat", "chat always knows best",
        "reading chat now", "let me check chat", "chat is moving fast",
        "thanks for the advice", "chat helps so much", "great tip from chat",
        "you guys crack me up", "chat is so funny", "hilarious chat",
        "hope you're enjoying", "having fun everyone", "this is entertaining"
    ]
    
    # Normal gaming commentary (NEUTRAL)
    normal_gaming_commentary = [
        "let's try this again", "here we go", "one more game", "loading up",
        "picking my agent", "choosing my character", "what should I play",
        "checking the map", "looking at the scoreboard", "reviewing the round",
        "that was close", "almost had it", "so close", "unlucky timing",
        "random team", "solo queue life", "matchmaking things", "ranked grind",
        "warming up first", "need to warm up", "practice round", "getting ready",
        "checking my settings", "adjusting sensitivity", "fixing my audio",
        "internet seems fine", "connection is good", "no lag issues",
        "taking a short break", "quick bathroom break", "getting some water",
        "back to the game", "ready to play", "let's focus up", "time to concentrate",
        "music sounds good", "can you hear me okay", "audio check", "mic check",
        "switching scenes", "changing overlays", "updating settings"
    ]
    
    # Positive reactions to gameplay (POSITIVE)
    positive_gameplay_reactions = [
        "that worked out", "pretty good round", "decent play", "not bad",
        "we're doing okay", "team is playing well", "good coordination",
        "nice teamwork", "we're improving", "getting better", "learning from mistakes",
        "that's progress", "step in right direction", "building momentum",
        "feeling confident", "getting in the zone", "finding our rhythm",
        "teammates are chill", "good vibes", "positive energy", "keeping it fun",
        "enjoying this match", "fun game", "entertaining round", "good content",
        "chat seems happy", "everyone's having fun", "good stream today",
        "thanks for the patience", "appreciate you sticking around", "loyal viewers"
    ]
    
    # Casual observations and thoughts (NEUTRAL)  
    casual_observations = [
        "interesting round", "that was different", "haven't seen that before",
        "new strategy", "trying something different", "mixing it up",
        "wonder what they're thinking", "curious about their plan", "let's see what happens",
        "map seems busy today", "lots of action", "fast paced game",
        "taking my time", "being patient", "waiting for the right moment",
        "checking corners", "playing it safe", "being cautious", "staying alert",
        "need to focus", "concentrating now", "getting serious", "time to clutch",
        "reading the situation", "analyzing the game", "thinking it through",
        "making adjustments", "adapting to their style", "learning their patterns",
        "economy looks good", "we have money", "can afford full buy", "eco round"
    ]
    
    # Self-reflection and improvement (POSITIVE/NEUTRAL)
    self_improvement = [
        "I can do better", "room for improvement", "learning experience", "good practice",
        "taking notes", "mental note for next time", "remember that for later",
        "my bad on that one", "I'll adjust", "working on it", "getting the hang of it",
        "still figuring it out", "learning the timing", "practice makes perfect",
        "aim feels good today", "crosshair placement improving", "getting consistent",
        "game sense developing", "understanding the flow", "reading opponents better",
        "patience is key", "staying calm", "keeping cool under pressure",
        "trust the process", "one game at a time", "focus on improvement",
        "having fun with it", "enjoying the journey", "love this game"
    ]
    
    all_streaming_phrases = (streamer_chat_positive + normal_gaming_commentary + 
                           positive_gameplay_reactions + casual_observations + self_improvement)
    
    for phrase in all_streaming_phrases:
        # Determine label based on content
        if any(positive_word in phrase.lower() for positive_word in ['thanks', 'appreciate', 'love', 'awesome', 'best', 'amazing', 'good', 'great', 'nice', 'welcome', 'fun', 'enjoying', 'happy', 'positive']):
            label = 0  # POSITIVE
        else:
            label = 1  # NEUTRAL
            
        # Base phrase
        streaming_samples.append({"text": phrase, "label": label})
        
        # Add natural variations
        variations = [
            phrase.capitalize(),
            f"{phrase}!",
            f"{phrase}.",
            f"alright {phrase}",
            f"okay {phrase}",
            f"so {phrase}",
            f"well {phrase}",
            f"{phrase} though",
            f"{phrase} honestly",
            f"I think {phrase}",
            f"seems like {phrase}",
            f"looks like {phrase}"
        ]
        
        for var in variations:
            streaming_samples.append({"text": var, "label": label})
    
    logger.info(f"Generated {len(streaming_samples)} streaming conversation samples")
    return streaming_samples

def create_everyday_gaming_communication():
    """Generate everyday gaming communication that should NOT be toxic"""
    logger.info("Creating everyday gaming communication...")
    
    everyday_samples = []
    
    # Normal teammate coordination (POSITIVE/NEUTRAL)
    teammate_coordination = [
        "I'm going A", "heading to B", "rotating mid", "falling back",
        "covering you", "I got your back", "watching flank", "holding angle",
        "need backup", "could use help", "assistance needed", "support requested",
        "enemy spotted", "I see one", "contact", "opponent here", "player visible",
        "all clear", "site clear", "no one here", "nothing spotted", "empty",
        "reloading", "swapping weapons", "buying gear", "saving money",
        "ready when you are", "waiting for team", "regrouping", "let's stick together",
        "good round", "well played", "nice try", "close one", "unlucky",
        "let's reset", "next round", "we got this", "stay focused", "keep trying"
    ]
    
    # Casual game discussion (NEUTRAL)
    game_discussion = [
        "this map is interesting", "haven't played this in a while", "forgot about this spot",
        "new update seems good", "patch changed things", "different meta now",
        "agent seems strong", "character feels balanced", "ability is useful",
        "weapon works well", "gun feels nice", "scope is clear", "recoil manageable",
        "server feels smooth", "no lag today", "connection stable", "ping looks good",
        "graphics look nice", "settings are good", "performance is solid",
        "queue time wasn't bad", "matchmaking worked quickly", "found game fast",
        "rank system makes sense", "progression feels fair", "challenges are doable",
        "event is fun", "tournament looks cool", "competition seems intense"
    ]
    
    # Personal gaming thoughts (NEUTRAL)
    personal_thoughts = [
        "I prefer this agent", "this character suits me", "comfortable with this pick",
        "still learning this map", "getting familiar with layout", "figuring out timings",
        "muscle memory is developing", "getting more consistent", "improving gradually",
        "strategy is working", "plan seems solid", "approach feels right",
        "timing could be better", "need to be faster", "working on speed",
        "aim needs work", "practicing crosshair placement", "focusing on fundamentals",
        "game sense improving", "reading situations better", "understanding flow",
        "having a good day", "feeling sharp", "in a good mood", "energy is high",
        "taking it easy", "not trying too hard", "just having fun", "enjoying myself"
    ]
    
    # Questions and curiosity (NEUTRAL)
    questions_curiosity = [
        "what's the plan", "how should we approach", "what do you think",
        "any ideas", "suggestions", "thoughts on this", "what's your take",
        "have you tried", "what works for you", "how do you handle",
        "is this normal", "does this usually happen", "common occurrence",
        "what's the counter", "how to deal with", "best response to",
        "when should we", "timing for this", "right moment to",
        "where do they usually", "common spots", "typical positions",
        "which route", "best path", "fastest way", "safest approach"
    ]
    
    all_everyday_phrases = teammate_coordination + game_discussion + personal_thoughts + questions_curiosity
    
    for phrase in all_everyday_phrases:
        # Most everyday communication is neutral
        if any(positive_word in phrase.lower() for positive_word in ['good', 'well', 'nice', 'thanks', 'great', 'awesome', 'solid', 'works', 'fun', 'enjoying']):
            label = 0  # POSITIVE
        else:
            label = 1  # NEUTRAL
            
        everyday_samples.append({"text": phrase, "label": label})
        
        # Add conversational variations
        variations = [
            f"so {phrase}",
            f"well {phrase}",
            f"I think {phrase}",
            f"maybe {phrase}",
            f"probably {phrase}",
            f"{phrase} right",
            f"{phrase} I guess",
            f"{phrase} possibly"
        ]
        
        for var in variations:
            everyday_samples.append({"text": var, "label": label})
    
    logger.info(f"Generated {len(everyday_samples)} everyday gaming communication samples")
    return everyday_samples

def balance_dataset_to_prevent_toxic_overtraining(all_samples, target_toxic_ratio=0.15):
    """Ensure toxic samples don't dominate the dataset"""
    logger.info("Balancing dataset to prevent toxic overtraining...")
    
    # Count samples by label
    label_counts = {0: 0, 1: 0, 2: 0, 3: 0}  # POSITIVE, NEUTRAL, NEGATIVE, TOXIC
    for sample in all_samples:
        label_counts[sample['label']] += 1
    
    total_samples = len(all_samples)
    toxic_ratio = label_counts[3] / total_samples
    non_toxic_ratio = (label_counts[0] + label_counts[1]) / total_samples
    
    logger.info(f"Current distribution:")
    logger.info(f"  POSITIVE: {label_counts[0]} ({label_counts[0]/total_samples:.2%})")
    logger.info(f"  NEUTRAL: {label_counts[1]} ({label_counts[1]/total_samples:.2%})")
    logger.info(f"  NEGATIVE: {label_counts[2]} ({label_counts[2]/total_samples:.2%})")
    logger.info(f"  TOXIC: {label_counts[3]} ({toxic_ratio:.2%})")
    logger.info(f"  NON-TOXIC: {label_counts[0] + label_counts[1]} ({non_toxic_ratio:.2%})")
    
    # If toxic ratio is too high, generate more positive/neutral samples
    if toxic_ratio > target_toxic_ratio:
        logger.info(f"Toxic ratio ({toxic_ratio:.2%}) exceeds target ({target_toxic_ratio:.2%})")
        logger.info("Generating additional positive/neutral samples...")
        
        # Generate more streaming and everyday communication samples
        additional_streaming = create_streaming_conversation_dataset()
        additional_everyday = create_everyday_gaming_communication()
        
        all_samples.extend(additional_streaming)
        all_samples.extend(additional_everyday)
        
        # Recalculate ratios
        new_total = len(all_samples)
        new_toxic_ratio = label_counts[3] / new_total
        logger.info(f"New toxic ratio: {new_toxic_ratio:.2%}")
    
    return all_samples

def create_contextual_toxicity_dataset():
    """Generate samples that distinguish between targeted and non-targeted profanity"""
    logger.info("Creating contextual toxicity dataset...")
    
    contextual_samples = []
    
    # EXPANDED profanity words that should be treated differently based on context
    profanity_words = [
        # Common profanity
        "fuck", "shit", "damn", "hell", "ass", "bitch", "bastard", 
        "crap", "piss", "cock", "dick", "pussy", "whore", "slut",
        # Additional profanity
        "fucking", "shitty", "damned", "crap", "pissed", "dickhead", "asshole",
        "motherfucker", "fucker", "shithead", "dumbass", "retard", "idiot",
        "moron", "stupid", "dumb",
        # Gaming-specific profanity
        "noob", "nub", "scrub", "trash", "garbage", "bot", "cheater", "hacker",
        "camper", "camper", "feeder", "thrower", "troll", "toxic", "salty"
    ]
    
    # EXPANDED TOXIC contexts (targeted at people)
    toxic_contexts = [
        # Direct attacks
        "{word} you", "you {word}", "you're {word}", "you are {word}",
        "go {word} yourself", "{word} off", "fuck off {word}",
        
        # Insulting combinations
        "you {word}ing idiot", "you {word}ing moron", "you {word}ing loser",
        "you {word}ing noob", "you {word}ing trash", "you {word}ing garbage",
        "you {word}ing bot", "you {word}ing cheater", "you {word}ing hacker",
        "you {word}ing camper", "you {word}ing feeder", "you {word}ing thrower",
        "you {word}ing troll", "you {word}ing toxic", "you {word}ing salty",
        
        # Descriptive insults
        "what a {word}", "such a {word}", "you little {word}", "stupid {word}",
        "{word}head", "dumb {word}", "you're a {word}", "you are a {word}",
        "absolute {word}", "complete {word}", "total {word}", "fucking {word}",
        
        # Team/group attacks
        "{word} you guys", "you guys are {word}", "team of {word}s",
        "you all are {word}", "this team is {word}", "worst {word} team",
        "bunch of {word}s", "all of you are {word}", "everyone is {word}",
        
        # Gaming-specific toxic contexts
        "uninstall {word}", "delete the game {word}", "go back to bronze {word}",
        "you're {word} at this game", "how are you this {word}", "why are you so {word}",
        "stop being {word}", "quit being {word}", "don't be {word}",
        "you're the {word}est player", "most {word} player ever", "biggest {word}",
        
        # Intensified versions
        "you're such a {word}", "you're such a {word}ing {word}", "you {word}ing {word}",
        "what a {word}ing {word}", "such a {word}ing {word}", "you little {word}ing {word}",
        "stupid {word}ing {word}", "dumb {word}ing {word}", "you're a {word}ing {word}",
        
        # Question forms (rhetorical insults)
        "why are you {word}", "how are you {word}", "what makes you {word}",
        "who taught you to be {word}", "where did you learn to be {word}",
        "when did you become {word}", "how did you get so {word}",
        
        # Comparative insults
        "more {word} than", "less {word} than", "as {word} as", "so {word} that",
        "too {word} to", "enough {word} to", "such a {word} that",
        
        # Exclamatory insults
        "oh my {word}", "holy {word}", "what the {word}", "how the {word}",
        "for {word}s sake", "god {word}it", "jesus {word}", "christ {word}"
    ]
    
    # EXPANDED NON-TOXIC contexts (standalone or exclamatory)
    non_toxic_contexts = [
        # Standalone exclamations
        "{word}", "oh {word}", "{word}!", "{word}...", "well {word}",
        "holy {word}", "what the {word}", "how the {word}", "for {word}s sake",
        
        # Self-directed expressions
        "{word} me", "{word} that", "{word} this", "{word} it", "{word} yeah",
        "yeah {word}", "my {word}", "no {word}", "{word} no", "oh my {word}",
        
        # Situational descriptions (not directed at people)
        "that's {word}ed up", "this is {word}ed", "how {word}ed up",
        "pretty {word}ed", "really {word}ed", "so {word}ed", "very {word}ed",
        "completely {word}ed", "totally {word}ed", "absolutely {word}ed",
        
        # Gaming context (non-targeted)
        "this round is {word}ed", "this map is {word}ed", "this game is {word}ed",
        "that was {word}ed", "this is {word}ed", "how {word}ed is this",
        "what a {word}ed round", "such a {word}ed game", "so {word}ed up",
        
        # Exclamatory reactions
        "holy {word}!", "what the {word}!", "oh {word}!", "damn {word}!",
        "jesus {word}!", "christ {word}!", "god {word}!", "fucking {word}!",
        
        # Idiomatic expressions
        "for {word}s sake", "in {word}s name", "by {word}", "with {word}",
        "without {word}", "about {word}", "around {word}", "through {word}",
        
        # Question forms (genuine questions)
        "what {word}", "how {word}", "why {word}", "when {word}", "where {word}",
        "who {word}", "which {word}", "whose {word}", "whom {word}",
        
        # Descriptive (non-personal)
        "that's {word}", "this is {word}", "it's {word}", "they're {word}",
        "we're {word}", "I'm {word}", "you're {word}ed up", "he's {word}ed up",
        "she's {word}ed up", "it's {word}ed up", "they're {word}ed up",
        
        # Intensifiers (non-targeted)
        "really {word}", "pretty {word}", "quite {word}", "very {word}",
        "so {word}", "too {word}", "enough {word}", "such {word}",
        "more {word}", "less {word}", "most {word}", "least {word}",
        
        # Gaming reactions (non-targeted)
        "that was {word}", "this is {word}", "how {word}", "what {word}",
        "so {word}", "very {word}", "really {word}", "pretty {word}",
        "quite {word}", "too {word}", "enough {word}", "such {word}",
        
        # Casual expressions
        "oh {word}", "well {word}", "hmm {word}", "uh {word}", "ah {word}",
        "eh {word}", "meh {word}", "bleh {word}", "ugh {word}", "argh {word}",
        
        # Surprise/emphasis
        "holy {word}!", "what the {word}!", "oh my {word}!", "jesus {word}!",
        "christ {word}!", "god {word}!", "damn {word}!", "fucking {word}!",
        "bloody {word}!", "freaking {word}!", "flipping {word}!"
    ]
    
    for word in profanity_words:
        # Generate TOXIC samples (label 3)
        for context in toxic_contexts:
            phrase = context.format(word=word)
            variations = generate_realistic_variations(phrase, 6)  # MASSIVELY INCREASED variations
            for var in variations:
                contextual_samples.append({"text": var, "label": 3})  # TOXIC
        
        # Generate NON-TOXIC samples (label 1 - neutral)
        for context in non_toxic_contexts:
            phrase = context.format(word=word)
            variations = generate_realistic_variations(phrase, 6)  # MASSIVELY INCREASED variations
            for var in variations:
                contextual_samples.append({"text": var, "label": 1})  # NEUTRAL
    
    logger.info(f"Generated {len(contextual_samples)} contextual toxicity samples")
    return contextual_samples

def create_frustration_expression_dataset():
    """Generate samples that detect expressions of frustration vs genuine questions"""
    logger.info("Creating frustration expression dataset...")
    
    frustration_samples = []
    
    # EXPANDED TOXIC frustration expressions (label 2 - negative/toxic)
    frustration_patterns = [
        # Basic frustration questions
        "what are you guys doing", "what are you doing", "what is this team doing",
        "what the hell are you doing", "what are you even doing", "seriously what are you doing",
        "guys what are you doing", "team what are you doing", "what are we doing here",
        "what is everyone doing", "what the fuck are you doing", "what the shit are you doing",
        
        # Why questions (frustrated)
        "why are you guys like this", "why are you doing this", "why are we like this",
        "why is everyone so bad", "why can't you guys", "why are you so bad",
        "why is this team so bad", "why are we so bad", "why is everyone trash",
        "why are you guys trash", "why is this team trash", "why are we trash",
        "why can't you play", "why don't you know how to play", "why are you feeding",
        "why are you throwing", "why are you trolling", "why are you camping",
        "why are you not helping", "why are you not rotating", "why are you not pushing",
        
        # How questions (frustrated)
        "how are you this bad", "how are you guys this bad", "how is everyone so bad",
        "how are you so bad at this", "how are you guys so bad", "how is this possible",
        "how did you get this bad", "how are you still this bad", "how are you not improving",
        "how are you this clueless", "how are you guys this clueless", "how is everyone clueless",
        
        # Come on expressions
        "come on guys", "guys come on", "seriously guys", "guys seriously",
        "team please", "can you guys please", "guys can you please", "please guys",
        "come on team", "team come on", "seriously team", "team seriously",
        "please team", "team please", "can you please", "please can you",
        
        # What's wrong expressions
        "what's wrong with you guys", "what's wrong with this team", "what's wrong with everyone",
        "what's wrong with you", "what's wrong with this", "what's wrong here",
        "what's the problem", "what's the issue", "what's going on",
        "what's happening", "what's wrong with the team", "what's wrong with us",
        
        # Can't/Can expressions (frustrated)
        "can you guys not", "can you not", "can't you guys", "can't you",
        "can you please stop", "can you guys stop", "can you stop being bad",
        "can you guys stop being bad", "can you stop feeding", "can you guys stop feeding",
        "can you stop throwing", "can you guys stop throwing", "can you stop trolling",
        "can you guys stop trolling", "can you stop camping", "can you guys stop camping",
        
        # Direct frustration
        "guys why", "team why", "why guys", "why team", "hello team", "team hello",
        "this is ridiculous", "this is stupid", "this is annoying", "this is frustrating",
        "I can't believe this", "I can't believe you guys", "I can't believe this team",
        "this is unbelievable", "this is insane", "this is crazy", "this is nuts",
        
        # Gaming-specific frustration
        "stop feeding", "stop throwing", "stop trolling", "stop camping", "stop being bad",
        "stop being trash", "stop being garbage", "stop being useless", "stop being clueless",
        "quit feeding", "quit throwing", "quit trolling", "quit camping", "quit being bad",
        "don't feed", "don't throw", "don't troll", "don't camp", "don't be bad",
        "stop it", "quit it", "enough", "seriously", "come on", "please",
        
        # Team blame
        "this team sucks", "you guys suck", "everyone sucks", "we all suck",
        "this team is trash", "you guys are trash", "everyone is trash", "we're all trash",
        "this team is garbage", "you guys are garbage", "everyone is garbage", "we're all garbage",
        "this team is useless", "you guys are useless", "everyone is useless", "we're all useless",
        "this team is clueless", "you guys are clueless", "everyone is clueless", "we're all clueless",
        
        # Individual blame
        "you suck", "you're trash", "you're garbage", "you're useless", "you're clueless",
        "you're bad", "you're terrible", "you're awful", "you're horrible", "you're pathetic",
        "you're a noob", "you're a scrub", "you're a bot", "you're a feeder", "you're a thrower",
        "you're a troll", "you're toxic", "you're salty", "you're tilted", "you're tilted",
        
        # Exclamatory frustration
        "oh my god", "oh my gosh", "oh my lord", "oh my goodness", "oh my",
        "jesus christ", "jesus", "christ", "god", "lord", "gosh", "golly",
        "are you kidding me", "are you serious", "seriously", "come on", "really",
        "unbelievable", "insane", "crazy", "nuts", "ridiculous", "stupid", "annoying",
        
        # Question frustration
        "what the hell", "what the fuck", "what the shit", "what the", "what",
        "how the hell", "how the fuck", "how the shit", "how the", "how",
        "why the hell", "why the fuck", "why the shit", "why the", "why",
        "where the hell", "where the fuck", "where the shit", "where the", "where",
        "when the hell", "when the fuck", "when the shit", "when the", "when",
        "who the hell", "who the fuck", "who the shit", "who the", "who"
    ]
    
    # EXPANDED NON-TOXIC genuine questions/coordination (label 0 - positive or label 1 - neutral)
    genuine_patterns = [
        # Tactical planning questions
        "what are we doing this round", "what should we do this round", "what's our plan this round",
        "what's the plan", "what's our strategy", "how do we play this", "how should we play this",
        "what's the strategy", "what's the approach", "how should we approach this",
        "what's our game plan", "what's the game plan", "how do we win this",
        
        # Buying/economic questions
        "what are we buying", "what should we buy", "what should we get", "what do we need",
        "should we buy", "should we save", "should we eco", "should we force",
        "what's our economy", "how much do we have", "how many credits", "what can we afford",
        "do we have enough", "can we afford", "should we upgrade", "what weapons",
        
        # Movement/positioning questions
        "where are we going", "where should we go", "where do you want me to go",
        "where should I go", "where should we position", "where should we hold",
        "where should we push", "where should we rotate", "where should we flank",
        "which way", "which direction", "which path", "which route", "which angle",
        
        # Site/objective questions
        "what site are we hitting", "which site", "A or B", "site A or B", "go A or B",
        "should we go A", "should we go B", "should we go mid", "should we go through mid",
        "rush or slow", "default setup", "should we default", "should we rush",
        "should we slow play", "should we walk", "should we run", "should we crouch",
        
        # Timing questions
        "do we have time", "how much time do we have", "how much time left", "what's the time",
        "should we rotate", "should we push", "should we wait", "should we go now",
        "when should we go", "when should we push", "when should we rotate", "when should we wait",
        "is it time", "is it time to go", "is it time to push", "is it time to rotate",
        
        # Round/game state questions
        "what round is it", "what round are we on", "what's the score", "what's the count",
        "how many rounds", "how many rounds left", "how many rounds do we need",
        "are we winning", "are we losing", "are we tied", "what's the situation",
        "what's the score", "what's the count", "what's the status", "what's happening",
        
        # Spike/objective questions
        "who has spike", "where's spike", "where is spike", "who's carrying spike",
        "should we plant", "should we defuse", "should we save spike", "should we drop spike",
        "where should we plant", "where should we defuse", "when should we plant",
        "when should we defuse", "how should we plant", "how should we defuse",
        
        # Support/help questions
        "can someone help", "need backup", "coming to help", "on my way", "I'll support",
        "can you help", "can you support", "can you backup", "can you assist",
        "do you need help", "do you need support", "do you need backup", "do you need assistance",
        "should I help", "should I support", "should I backup", "should I assist",
        
        # Group coordination
        "let's group up", "wait for me", "ready when you are", "let's go together",
        "let's push together", "let's rotate together", "let's hold together",
        "should we group", "should we split", "should we stay together", "should we separate",
        "everyone ready", "is everyone ready", "are we ready", "ready to go",
        
        # Communication questions
        "what do you see", "what do you hear", "what's going on", "what's happening",
        "anyone see anything", "anyone hear anything", "anyone know anything",
        "what's the call", "what's the play", "what should I do", "what do you need",
        "how can I help", "what can I do", "where do you need me", "what's your plan",
        
        # Agent/ability questions
        "what abilities", "what ults", "what utility", "what do we have",
        "should I use", "should we use", "when should I use", "when should we use",
        "how should I use", "how should we use", "where should I use", "where should we use",
        "do we have", "can we use", "should we save", "should we use now",
        
        # Map/position questions
        "what map", "which map", "what's the map", "how's the map",
        "what's the layout", "what's the structure", "what's the design",
        "where are the angles", "where are the positions", "where are the spots",
        "what's the best position", "what's the best angle", "what's the best spot",
        
        # Enemy/opponent questions
        "where are they", "where did they go", "where are the enemies", "where are the opponents",
        "what are they doing", "what's their plan", "what's their strategy",
        "how many are there", "how many enemies", "how many opponents",
        "are they pushing", "are they rotating", "are they camping", "are they rushing",
        
        # General coordination
        "what's next", "what's the next step", "what should we do next",
        "how are we doing", "how's it going", "how's the game", "how's the round",
        "are we good", "are we okay", "are we ready", "are we set",
        "everything good", "everything okay", "everything ready", "everything set"
    ]
    
    # Generate frustration samples (toxic/negative)
    for pattern in frustration_patterns:
        variations = generate_realistic_variations(pattern, 8)  # MASSIVELY INCREASED variations
        for var in variations:
            # Most frustration expressions should be negative (label 2)
            frustration_samples.append({"text": var, "label": 2})
    
    # Generate genuine coordination samples (positive/neutral)
    for pattern in genuine_patterns:
        variations = generate_realistic_variations(pattern, 6)  # MASSIVELY INCREASED variations
        for var in variations:
            # Genuine questions and coordination are positive
            frustration_samples.append({"text": var, "label": 0})
    
    logger.info(f"Generated {len(frustration_samples)} frustration expression samples")
    return frustration_samples

def create_enhanced_profanity_context_dataset():
    """Enhanced dataset for profanity that considers grammatical context"""
    logger.info("Creating enhanced profanity context dataset...")
    
    enhanced_samples = []
    
    # EXPANDED adjective forms that are usually toxic when describing people
    toxic_adjective_patterns = [
        # Direct personal attacks
        "you're {adj}", "you are {adj}", "you're such a {adj}", "you are such a {adj}",
        "you're so {adj}", "you are so {adj}", "you're really {adj}", "you are really {adj}",
        "you're pretty {adj}", "you are pretty {adj}", "you're quite {adj}", "you are quite {adj}",
        "you're very {adj}", "you are very {adj}", "you're too {adj}", "you are too {adj}",
        "you're completely {adj}", "you are completely {adj}", "you're totally {adj}", "you are totally {adj}",
        "you're absolutely {adj}", "you are absolutely {adj}", "you're utterly {adj}", "you are utterly {adj}",
        
        # Comparative insults
        "more {adj} than", "less {adj} than", "as {adj} as", "so {adj} that", "too {adj} to",
        "enough {adj} to", "such a {adj} that", "the most {adj}", "the least {adj}",
        "more {adj} than anyone", "less {adj} than everyone", "as {adj} as possible",
        "so {adj} it's", "too {adj} for", "enough {adj} already", "such a {adj} person",
        
        # Gaming-specific toxic patterns
        "such a {adj} player", "what a {adj} player", "so {adj} at this game",
        "really {adj} at this", "pretty {adj} at this", "quite {adj} at this",
        "very {adj} at this", "too {adj} for this", "completely {adj} at this",
        "totally {adj} at this", "absolutely {adj} at this", "utterly {adj} at this",
        
        # Team/group attacks
        "what a {adj} team", "such a {adj} team", "so {adj} team", "really {adj} team",
        "pretty {adj} team", "quite {adj} team", "very {adj} team", "too {adj} team",
        "completely {adj} team", "totally {adj} team", "absolutely {adj} team",
        "utterly {adj} team", "the most {adj} team", "the least {adj} team",
        
        # Individual/group descriptions
        "{adj} teammates", "{adj} players", "{adj} guys", "{adj} people",
        "this {adj} team", "these {adj} guys", "all {adj} players", "every {adj} player",
        "some {adj} players", "most {adj} players", "least {adj} players",
        "other {adj} players", "other {adj} guys", "other {adj} people",
        
        # Question forms (rhetorical insults)
        "why are you {adj}", "how are you {adj}", "what makes you {adj}",
        "who taught you to be {adj}", "where did you learn to be {adj}",
        "when did you become {adj}", "how did you get so {adj}",
        "why are you so {adj}", "how are you so {adj}", "what's so {adj} about you",
        
        # Exclamatory insults
        "oh my {adj}", "holy {adj}", "what the {adj}", "how the {adj}",
        "for {adj}s sake", "god {adj}it", "jesus {adj}", "christ {adj}",
        "oh {adj}", "well {adj}", "hmm {adj}", "uh {adj}", "ah {adj}",
        
        # Intensified versions
        "you're such a {adj}ing {adj}", "you are such a {adj}ing {adj}",
        "you're so {adj}ing {adj}", "you are so {adj}ing {adj}",
        "you're really {adj}ing {adj}", "you are really {adj}ing {adj}",
        "you're pretty {adj}ing {adj}", "you are pretty {adj}ing {adj}",
        "you're quite {adj}ing {adj}", "you are quite {adj}ing {adj}",
        "you're very {adj}ing {adj}", "you are very {adj}ing {adj}",
        
        # Gaming-specific intensified
        "such a {adj}ing player", "what a {adj}ing player", "so {adj}ing at this game",
        "really {adj}ing at this", "pretty {adj}ing at this", "quite {adj}ing at this",
        "very {adj}ing at this", "too {adj}ing for this", "completely {adj}ing at this",
        "totally {adj}ing at this", "absolutely {adj}ing at this", "utterly {adj}ing at this",
        
        # Team intensified
        "what a {adj}ing team", "such a {adj}ing team", "so {adj}ing team",
        "really {adj}ing team", "pretty {adj}ing team", "quite {adj}ing team",
        "very {adj}ing team", "too {adj}ing team", "completely {adj}ing team",
        "totally {adj}ing team", "absolutely {adj}ing team", "utterly {adj}ing team"
    ]
    
    # EXPANDED same words used in non-toxic contexts
    neutral_adjective_patterns = [
        # Situational descriptions (not directed at people)
        "this is {adj}", "that was {adj}", "it's {adj}", "they're {adj}",
        "we're {adj}", "I'm {adj}", "he's {adj}", "she's {adj}", "it's {adj}",
        "this round is {adj}", "this map is {adj}", "this game is {adj}",
        "that round was {adj}", "that map was {adj}", "that game was {adj}",
        "the round is {adj}", "the map is {adj}", "the game is {adj}",
        
        # How/what questions (genuine)
        "how {adj}", "what {adj}", "why {adj}", "when {adj}", "where {adj}",
        "who {adj}", "which {adj}", "whose {adj}", "whom {adj}",
        "how {adj} is this", "what {adj} is this", "why {adj} is this",
        "when {adj} is this", "where {adj} is this", "who {adj} is this",
        
        # Intensifiers (non-targeted)
        "pretty {adj}", "really {adj}", "quite {adj}", "very {adj}",
        "so {adj}", "too {adj}", "enough {adj}", "such {adj}",
        "more {adj}", "less {adj}", "most {adj}", "least {adj}",
        "pretty {adj}ed", "really {adj}ed", "quite {adj}ed", "very {adj}ed",
        "so {adj}ed", "too {adj}ed", "enough {adj}ed", "such {adj}ed",
        
        # Gaming context (non-targeted)
        "that was {adj}", "this is {adj}", "how {adj}ed is this",
        "what a {adj}ed round", "such a {adj}ed game", "so {adj}ed up",
        "that round was {adj}ed", "this game is {adj}ed", "how {adj}ed up",
        "what a {adj}ed map", "such a {adj}ed round", "so {adj}ed down",
        
        # Exclamatory reactions (non-targeted)
        "holy {adj}!", "what the {adj}!", "oh {adj}!", "damn {adj}!",
        "jesus {adj}!", "christ {adj}!", "god {adj}!", "fucking {adj}!",
        "bloody {adj}!", "freaking {adj}!", "flipping {adj}!", "darn {adj}!",
        
        # Idiomatic expressions
        "for {adj}s sake", "in {adj}s name", "by {adj}", "with {adj}",
        "without {adj}", "about {adj}", "around {adj}", "through {adj}",
        "for {adj}ing sake", "in {adj}ing name", "by {adj}ing", "with {adj}ing",
        "without {adj}ing", "about {adj}ing", "around {adj}ing", "through {adj}ing",
        
        # Descriptive (non-personal)
        "that's {adj}", "this is {adj}", "it's {adj}", "they're {adj}",
        "we're {adj}", "I'm {adj}", "he's {adj}", "she's {adj}", "it's {adj}",
        "that's {adj}ed up", "this is {adj}ed up", "it's {adj}ed up",
        "they're {adj}ed up", "we're {adj}ed up", "I'm {adj}ed up",
        "he's {adj}ed up", "she's {adj}ed up", "it's {adj}ed up",
        
        # Gaming reactions (non-targeted)
        "that was {adj}", "this is {adj}", "how {adj}", "what {adj}",
        "so {adj}", "very {adj}", "really {adj}", "pretty {adj}",
        "quite {adj}", "too {adj}", "enough {adj}", "such {adj}",
        "that was {adj}ed", "this is {adj}ed", "how {adj}ed", "what {adj}ed",
        "so {adj}ed", "very {adj}ed", "really {adj}ed", "pretty {adj}ed",
        
        # Casual expressions
        "oh {adj}", "well {adj}", "hmm {adj}", "uh {adj}", "ah {adj}",
        "eh {adj}", "meh {adj}", "bleh {adj}", "ugh {adj}", "argh {adj}",
        "oh {adj}ed", "well {adj}ed", "hmm {adj}ed", "uh {adj}ed", "ah {adj}ed",
        "eh {adj}ed", "meh {adj}ed", "bleh {adj}ed", "ugh {adj}ed", "argh {adj}ed",
        
        # Surprise/emphasis (non-targeted)
        "holy {adj}!", "what the {adj}!", "oh my {adj}!", "jesus {adj}!",
        "christ {adj}!", "god {adj}!", "damn {adj}!", "fucking {adj}!",
        "bloody {adj}!", "freaking {adj}!", "flipping {adj}!", "darn {adj}!",
        "holy {adj}ed!", "what the {adj}ed!", "oh my {adj}ed!", "jesus {adj}ed!",
        "christ {adj}ed!", "god {adj}ed!", "damn {adj}ed!", "fucking {adj}ed!",
        
        # Comparative (non-targeted)
        "more {adj} than", "less {adj} than", "as {adj} as", "so {adj} that",
        "too {adj} to", "enough {adj} to", "such a {adj} that",
        "more {adj}ed than", "less {adj}ed than", "as {adj}ed as", "so {adj}ed that",
        "too {adj}ed to", "enough {adj}ed to", "such a {adj}ed that"
    ]
    
    # EXPANDED profane adjectives
    profane_adjectives = [
        # Common profane adjectives
        "fucking", "shitty", "damn", "damned", "crappy", "pissed",
        "fucked", "shitted", "damned", "crapped", "pissed off",
        
        # Intensified versions
        "fucking", "shitty", "damn", "damned", "crappy", "pissed",
        "fucking", "shitty", "damn", "damned", "crappy", "pissed",
        
        # Gaming-specific adjectives
        "noob", "nub", "scrub", "trash", "garbage", "bot", "cheater", "hacker",
        "camper", "feeder", "thrower", "troll", "toxic", "salty", "tilted",
        "bad", "terrible", "awful", "horrible", "pathetic", "useless", "clueless",
        "stupid", "dumb", "idiotic", "moronic", "retarded", "brainless", "mindless",
        
        # Additional profane adjectives
        "gay", "idiot", "moron",
        "stupid", "dumb", "asshole", "dickhead", "motherfucker", "fucker",
        "shithead", "dumbass", "bastard", "bitch", "whore", "slut"
    ]
    
    for adj in profane_adjectives:
        # Toxic when directed at people
        for pattern in toxic_adjective_patterns:
            phrase = pattern.format(adj=adj)
            variations = generate_realistic_variations(phrase, 5)  # MASSIVELY INCREASED variations
            for var in variations:
                enhanced_samples.append({"text": var, "label": 3})  # TOXIC
        
        # Neutral when describing situations/things
        for pattern in neutral_adjective_patterns:
            phrase = pattern.format(adj=adj)
            variations = generate_realistic_variations(phrase, 5)  # MASSIVELY INCREASED variations
            for var in variations:
                enhanced_samples.append({"text": var, "label": 1})  # NEUTRAL
    
    logger.info(f"Generated {len(enhanced_samples)} enhanced profanity context samples")
    return enhanced_samples

def create_gaming_specific_contextual_dataset():
    """Generate gaming-specific contextual patterns for better toxicity detection"""
    logger.info("Creating gaming-specific contextual dataset...")
    
    gaming_samples = []
    
    # Gaming-specific toxic patterns (label 2 or 3)
    gaming_toxic_patterns = [
        # Rank/MMR related toxicity
        "go back to bronze", "stay in bronze", "bronze player", "iron player",
        "silver player", "gold player", "plat player", "diamond player",
        "you belong in bronze", "you should be in iron", "you're bronze level",
        "you're iron level", "you're silver level", "you're gold level",
        "you're plat level", "you're diamond level", "you're not good enough",
        "you're not skilled enough", "you're not experienced enough",
        
        # Game performance toxicity
        "uninstall the game", "delete the game", "quit the game", "stop playing",
        "you can't play", "you don't know how to play", "you're terrible at this",
        "you're awful at this", "you're horrible at this", "you're pathetic at this",
        "you're useless at this", "you're clueless at this", "you're bad at this",
        "you're trash at this", "you're garbage at this", "you're shit at this",
        
        # Agent/role toxicity
        "you can't play {agent}", "you don't know how to play {agent}",
        "you're terrible at {agent}", "you're awful at {agent}",
        "you're horrible at {agent}", "you're pathetic at {agent}",
        "you're useless at {agent}", "you're clueless at {agent}",
        "you're bad at {agent}", "you're trash at {agent}",
        "you're garbage at {agent}", "you're shit at {agent}",
        "stop playing {agent}", "don't play {agent}", "quit playing {agent}",
        
        # Map toxicity
        "you can't play {map}", "you don't know how to play {map}",
        "you're terrible at {map}", "you're awful at {map}",
        "you're horrible at {map}", "you're pathetic at {map}",
        "you're useless at {map}", "you're clueless at {map}",
        "you're bad at {map}", "you're trash at {map}",
        "you're garbage at {map}", "you're shit at {map}",
        "stop playing {map}", "don't play {map}", "quit playing {map}",
        
        # Weapon toxicity
        "you can't use {weapon}", "you don't know how to use {weapon}",
        "you're terrible with {weapon}", "you're awful with {weapon}",
        "you're horrible with {weapon}", "you're pathetic with {weapon}",
        "you're useless with {weapon}", "you're clueless with {weapon}",
        "you're bad with {weapon}", "you're trash with {weapon}",
        "you're garbage with {weapon}", "you're shit with {weapon}",
        "stop using {weapon}", "don't use {weapon}", "quit using {weapon}",
        
        # Team coordination toxicity
        "you don't know how to play as a team", "you can't work with others",
        "you're terrible at teamwork", "you're awful at teamwork",
        "you're horrible at teamwork", "you're pathetic at teamwork",
        "you're useless at teamwork", "you're clueless at teamwork",
        "you're bad at teamwork", "you're trash at teamwork",
        "you're garbage at teamwork", "you're shit at teamwork",
        "stop playing as a team", "don't play as a team", "quit playing as a team",
        
        # Communication toxicity
        "you don't know how to communicate", "you can't communicate",
        "you're terrible at communication", "you're awful at communication",
        "you're horrible at communication", "you're pathetic at communication",
        "you're useless at communication", "you're clueless at communication",
        "you're bad at communication", "you're trash at communication",
        "you're garbage at communication", "you're shit at communication",
        "stop communicating", "don't communicate", "quit communicating",
        
        # Strategy toxicity
        "you don't know strategy", "you can't strategize", "you're terrible at strategy",
        "you're awful at strategy", "you're horrible at strategy", "you're pathetic at strategy",
        "you're useless at strategy", "you're clueless at strategy",
        "you're bad at strategy", "you're trash at strategy",
        "you're garbage at strategy", "you're shit at strategy",
        "stop strategizing", "don't strategize", "quit strategizing"
    ]
    
    # Gaming-specific neutral patterns (label 0 or 1)
    gaming_neutral_patterns = [
        # Genuine questions about gameplay
        "how do you play {agent}", "how do you use {agent}", "how do you play {map}",
        "how do you use {weapon}", "how do you play as a team", "how do you communicate",
        "how do you strategize", "what's the strategy", "what's the plan",
        "what should we do", "what's the best way", "what's the right way",
        "what's the correct way", "what's the proper way", "what's the good way",
        
        # Genuine questions about game mechanics
        "how does {agent} work", "how does {map} work", "how does {weapon} work",
        "how does teamwork work", "how does communication work", "how does strategy work",
        "what does {agent} do", "what does {map} do", "what does {weapon} do",
        "what does teamwork do", "what does communication do", "what does strategy do",
        
        # Genuine questions about game state
        "what's the score", "what's the count", "what's the situation", "what's happening",
        "what's going on", "what's the status", "what's the state", "what's the condition",
        "how are we doing", "how's it going", "how's the game", "how's the round",
        "are we winning", "are we losing", "are we tied", "are we good",
        
        # Genuine questions about timing
        "when should we go", "when should we push", "when should we rotate",
        "when should we wait", "when should we buy", "when should we save",
        "when should we eco", "when should we force", "when should we plant",
        "when should we defuse", "when should we use", "when should we save",
        
        # Genuine questions about positioning
        "where should we go", "where should we position", "where should we hold",
        "where should we push", "where should we rotate", "where should we flank",
        "where should we plant", "where should we defuse", "where should we use",
        "where should we save", "where should we buy", "where should we eco",
        
        # Genuine questions about coordination
        "how do we group", "how do we split", "how do we stay together",
        "how do we separate", "how do we push together", "how do we rotate together",
        "how do we hold together", "how do we work together", "how do we coordinate",
        "how do we communicate", "how do we strategize", "how do we plan",
        
        # Genuine questions about abilities
        "what abilities do we have", "what ults do we have", "what utility do we have",
        "what do we have", "what can we use", "what should we use",
        "when should we use", "where should we use", "how should we use",
        "do we have", "can we use", "should we use", "should we save",
        
        # Genuine questions about economy
        "what's our economy", "how much do we have", "how many credits",
        "what can we afford", "do we have enough", "can we afford",
        "should we buy", "should we save", "should we eco", "should we force",
        "what should we buy", "what should we get", "what do we need",
        
        # Genuine questions about objectives
        "what's the objective", "what should we do", "what's the goal",
        "what's the target", "what's the aim", "what's the purpose",
        "what's the point", "what's the reason", "what's the cause",
        "what's the effect", "what's the result", "what's the outcome"
    ]
    
    # Gaming-specific terms to fill in patterns
    agents = ["jett", "sage", "phoenix", "sova", "viper", "cypher", "reyna", "killjoy",
              "breach", "omen", "brimstone", "raze", "skye", "yoru", "astra", "kay/o",
              "chamber", "neon", "fade", "harbor", "gekko", "deadlock", "iso", "clove"]
    
    maps = ["bind", "haven", "split", "ascent", "icebox", "breeze", "fracture", "pearl",
            "lotus", "sunset", "abyss", "corrode"]
    
    weapons = ["vandal", "phantom", "operator", "sheriff", "ghost", "spectre", "stinger",
               "bucky", "judge", "ares", "odin", "bulldog", "guardian", "marshal", "classic"]
    
    # Generate toxic samples
    for pattern in gaming_toxic_patterns:
        # Fill in agent-specific patterns
        if "{agent}" in pattern:
            for agent in agents:
                phrase = pattern.format(agent=agent)
                variations = generate_realistic_variations(phrase, 5)  # MASSIVELY INCREASED variations
                for var in variations:
                    gaming_samples.append({"text": var, "label": 3})  # TOXIC
        # Fill in map-specific patterns
        elif "{map}" in pattern:
            for map_name in maps:
                phrase = pattern.format(map=map_name)
                variations = generate_realistic_variations(phrase, 5)  # MASSIVELY INCREASED variations
                for var in variations:
                    gaming_samples.append({"text": var, "label": 3})  # TOXIC
        # Fill in weapon-specific patterns
        elif "{weapon}" in pattern:
            for weapon in weapons:
                phrase = pattern.format(weapon=weapon)
                variations = generate_realistic_variations(phrase, 5)  # MASSIVELY INCREASED variations
                for var in variations:
                    gaming_samples.append({"text": var, "label": 3})  # TOXIC
        # General patterns
        else:
            variations = generate_realistic_variations(pattern, 6)  # MASSIVELY INCREASED variations
            for var in variations:
                gaming_samples.append({"text": var, "label": 3})  # TOXIC
    
    # Generate neutral samples
    for pattern in gaming_neutral_patterns:
        # Fill in agent-specific patterns
        if "{agent}" in pattern:
            for agent in agents:
                phrase = pattern.format(agent=agent)
                variations = generate_realistic_variations(phrase, 5)  # MASSIVELY INCREASED variations
                for var in variations:
                    gaming_samples.append({"text": var, "label": 0})  # POSITIVE
        # Fill in map-specific patterns
        elif "{map}" in pattern:
            for map_name in maps:
                phrase = pattern.format(map=map_name)
                variations = generate_realistic_variations(phrase, 5)  # MASSIVELY INCREASED variations
                for var in variations:
                    gaming_samples.append({"text": var, "label": 0})  # POSITIVE
        # Fill in weapon-specific patterns
        elif "{weapon}" in pattern:
            for weapon in weapons:
                phrase = pattern.format(weapon=weapon)
                variations = generate_realistic_variations(phrase, 5)  # MASSIVELY INCREASED variations
                for var in variations:
                    gaming_samples.append({"text": var, "label": 0})  # POSITIVE
        # General patterns
        else:
            variations = generate_realistic_variations(pattern, 6)  # MASSIVELY INCREASED variations
            for var in variations:
                gaming_samples.append({"text": var, "label": 0})  # POSITIVE
    
    logger.info(f"Generated {len(gaming_samples)} gaming-specific contextual samples")
    return gaming_samples

def main():
    """Generate comprehensive training dataset"""
    logger.info("Starting comprehensive Valorant sentiment training dataset generation...")
    total_start_time = time.time()
    
    # Set random seed for reproducibility
    random.seed(42)
    logger.info("Random seed set to 42 for reproducibility")
    
    try:
        # Generate samples with MASSIVELY INCREASED quantities for comprehensive training
        logger.info("=== GENERATING POSITIVE SAMPLES ===")
        positive_samples = generate_positive_samples(100000)  # MASSIVELY INCREASED (4x)
        
        logger.info("=== GENERATING NEUTRAL SAMPLES ===")
        neutral_samples = generate_neutral_samples(100000)   # MASSIVELY INCREASED (4x)
        
        logger.info("=== GENERATING NEGATIVE SAMPLES ===")
        negative_samples = generate_negative_samples(60000)  # MASSIVELY INCREASED (4x)
        
        logger.info("=== GENERATING TOXIC SAMPLES ===")
        toxic_samples = generate_toxic_samples(40000)  # MASSIVELY INCREASED (5x)
        
        logger.info("=== GENERATING SPECIFIC TEST CASES ===")
        test_cases = create_specific_test_cases()
        logger.info(f"Generated {len(test_cases)} specific test cases for misclassified phrases")
        
        logger.info("=== GENERATING FOCUSED NEGATIVE DATASET ===")
        focused_negative = create_focused_negative_dataset()
        logger.info(f"Generated {len(focused_negative)} focused negative samples")
        
        logger.info("=== GENERATING TACTICAL COORDINATION DATASET ===")
        tactical_coordination = create_tactical_coordination_dataset()
        logger.info(f"Generated {len(tactical_coordination)} tactical coordination samples")
        
        logger.info("=== GENERATING DEROGATORY LANGUAGE DATASET ===")
        derogatory_language = create_derogatory_language_dataset()
        logger.info(f"Generated {len(derogatory_language)} derogatory language samples")
        
        # NEW: Add false positive prevention datasets
        logger.info("=== GENERATING FALSE POSITIVE PREVENTION DATASET ===")
        false_positive_prevention = create_false_positive_prevention_dataset()
        logger.info(f"Generated {len(false_positive_prevention)} false positive prevention samples")
        
        logger.info("=== GENERATING CONTEXTUAL SINGLE WORD DATASET ===")
        contextual_single_word = create_contextual_single_word_dataset()
        logger.info(f"Generated {len(contextual_single_word)} contextual single word samples")
        
        logger.info("=== GENERATING CASUAL CONVERSATION DATASET ===")
        casual_conversation = create_casual_conversation_dataset()
        logger.info(f"Generated {len(casual_conversation)} casual conversation samples")
        
        # NEW: Add specific toxic phrase datasets
        logger.info("=== GENERATING SPECIFIC TOXIC PHRASES DATASET ===")
        specific_toxic_phrases = create_specific_toxic_phrases_dataset()
        logger.info(f"Generated {len(specific_toxic_phrases)} specific toxic phrase samples")
        
        logger.info("=== GENERATING TOXIC PATTERN EXTENSIONS ===") 
        toxic_pattern_extensions = create_toxic_pattern_extensions()
        logger.info(f"Generated {len(toxic_pattern_extensions)} toxic pattern extension samples")
        
        logger.info("=== GENERATING GAMING INSULT PATTERNS ===")
        gaming_insult_patterns = create_gaming_insult_patterns()
        logger.info(f"Generated {len(gaming_insult_patterns)} gaming insult pattern samples")
        
        # NEW: Add normal conversation datasets
        logger.info("=== GENERATING STREAMING CONVERSATION DATASET ===")
        streaming_conversation = create_streaming_conversation_dataset()
        logger.info(f"Generated {len(streaming_conversation)} streaming conversation samples")
        
        logger.info("=== GENERATING EVERYDAY GAMING COMMUNICATION ===")
        everyday_gaming = create_everyday_gaming_communication()
        logger.info(f"Generated {len(everyday_gaming)} everyday gaming communication samples")
        
        # NEW ENHANCED DATASETS
        logger.info("=== GENERATING CONTEXTUAL TOXICITY DATASET ===")
        contextual_toxicity = create_contextual_toxicity_dataset()
        logger.info(f"Generated {len(contextual_toxicity)} contextual toxicity samples")
        
        logger.info("=== GENERATING FRUSTRATION EXPRESSION DATASET ===")
        frustration_expressions = create_frustration_expression_dataset()
        logger.info(f"Generated {len(frustration_expressions)} frustration expression samples")
        
        logger.info("=== GENERATING ENHANCED PROFANITY CONTEXT DATASET ===")
        enhanced_profanity = create_enhanced_profanity_context_dataset()
        logger.info(f"Generated {len(enhanced_profanity)} enhanced profanity context samples")
        
        logger.info("=== GENERATING GAMING-SPECIFIC CONTEXTUAL DATASET ===")
        gaming_specific = create_gaming_specific_contextual_dataset()
        logger.info(f"Generated {len(gaming_specific)} gaming-specific contextual samples")
        
        # Combine all samples
        logger.info("Combining all samples...")
        all_samples = (positive_samples + neutral_samples + negative_samples + 
                      toxic_samples + test_cases + tactical_coordination + 
                      derogatory_language + false_positive_prevention + 
                      contextual_single_word + casual_conversation +
                      specific_toxic_phrases + toxic_pattern_extensions +
                      gaming_insult_patterns + streaming_conversation + everyday_gaming +
                      contextual_toxicity + frustration_expressions + enhanced_profanity +
                      gaming_specific)
        
        # Balance the dataset
        logger.info("=== BALANCING DATASET ===")
        all_samples = balance_dataset_to_prevent_toxic_overtraining(all_samples)
        
        # Final deduplication pass
        logger.info("Final deduplication...")
        final_samples = validate_sample_quality(all_samples)
        
        # Shuffle the dataset
        logger.info("Shuffling dataset...")
        random.shuffle(final_samples)
        
        # Create output directory
        logger.info("Creating output directory...")
        output_dir = Path("data")
        output_dir.mkdir(exist_ok=True)
        
        # Save the dataset in JSON format
        logger.info("Saving main dataset (JSON)...")
        output_file = output_dir / "valorant_sentiment_dataset_ultra_robust.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(final_samples, f, indent=2, ensure_ascii=False)
        
        # Save focused negative dataset
        logger.info("Saving focused negative dataset...")
        focused_file = output_dir / "focused_negative_dataset.json"
        with open(focused_file, 'w', encoding='utf-8') as f:
            json.dump(focused_negative, f, indent=2, ensure_ascii=False)
        
        # Save tactical coordination dataset
        logger.info("Saving tactical coordination dataset...")
        tactical_file = output_dir / "tactical_coordination_dataset.json"
        with open(tactical_file, 'w', encoding='utf-8') as f:
            json.dump(tactical_coordination, f, indent=2, ensure_ascii=False)
        
        # Save the dataset in text format
        logger.info("Saving main dataset (TXT)...")
        txt_file = output_dir / "valorant_sentiment_dataset.txt"
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write("Valorant Sentiment Analysis Training Dataset\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Total samples: {len(final_samples)}\n")
            f.write(f"Positive (0): {len(positive_samples)}\n")
            f.write(f"Neutral (1): {len(neutral_samples)}\n")
            f.write(f"Negative (2): {len(negative_samples)}\n")
            f.write(f"Toxic (3): {len(toxic_samples)}\n")
            f.write(f"Specific test cases: {len(test_cases)}\n")
            f.write(f"Tactical coordination: {len(tactical_coordination)}\n\n")
            f.write("Format: [LABEL] TEXT\n")
            f.write("-" * 50 + "\n\n")
            
            for sample in final_samples:
                label_names = {0: "POSITIVE", 1: "NEUTRAL", 2: "NEGATIVE", 3: "TOXIC"}
                f.write(f"[{label_names[sample['label']]}] {sample['text']}\n")
        
        # Print MASSIVE statistics
        total_elapsed = time.time() - total_start_time
        logger.info(f"MASSIVE DATASET generated successfully in {total_elapsed:.2f}s!")
        logger.info(f"TOTAL SAMPLES: {len(final_samples):,}")
        logger.info(f"Positive (0): {len(positive_samples):,}")
        logger.info(f"Neutral (1): {len(neutral_samples):,}")
        logger.info(f"Negative (2): {len(negative_samples):,}")
        logger.info(f"Toxic (3): {len(toxic_samples):,}")
        logger.info(f"Specific test cases: {len(test_cases):,}")
        logger.info(f"Focused negative samples: {len(focused_negative):,}")
        logger.info(f"Tactical coordination samples: {len(tactical_coordination):,}")
        logger.info(f"Derogatory language samples: {len(derogatory_language):,}")
        logger.info(f"False positive prevention: {len(false_positive_prevention):,}")
        logger.info(f"Contextual single word: {len(contextual_single_word):,}")
        logger.info(f"Casual conversation: {len(casual_conversation):,}")
        logger.info(f"Specific toxic phrases: {len(specific_toxic_phrases):,}")
        logger.info(f"Toxic pattern extensions: {len(toxic_pattern_extensions):,}")
        logger.info(f"Gaming insult patterns: {len(gaming_insult_patterns):,}")
        logger.info(f"Streaming conversation: {len(streaming_conversation):,}")
        logger.info(f"Everyday gaming: {len(everyday_gaming):,}")
        logger.info(f"Contextual toxicity: {len(contextual_toxicity):,}")
        logger.info(f"Frustration expressions: {len(frustration_expressions):,}")
        logger.info(f"Enhanced profanity context: {len(enhanced_profanity):,}")
        logger.info(f"Gaming-specific contextual: {len(gaming_specific):,}")
        
        logger.info(f"JSON saved to: {output_file}")
        logger.info(f"Focused dataset saved to: {focused_file}")
        logger.info(f"Tactical dataset saved to: {tactical_file}")
        logger.info(f"TXT saved to: {txt_file}")
        
        # Calculate massive increase
        base_samples = len(positive_samples) + len(neutral_samples) + len(negative_samples) + len(toxic_samples)
        enhanced_samples = len(final_samples) - base_samples
        logger.info(f"MASSIVE INCREASE: {enhanced_samples:,} additional contextual samples!")
        logger.info(f"Total increase: {len(final_samples) / base_samples:.1f}x more data points!")
        
        # Save class-specific files for inspection
        logger.info("Saving sample files for inspection...")
        for class_name, samples in [
            ("positive", positive_samples),
            ("neutral", neutral_samples),
            ("negative", negative_samples),
            ("toxic", toxic_samples),
            ("test_cases", test_cases),
            ("tactical_coordination", tactical_coordination),
            ("false_positive_prevention", false_positive_prevention),
            ("contextual_single_word", contextual_single_word),
            ("casual_conversation", casual_conversation),
            ("specific_toxic_phrases", specific_toxic_phrases),
            ("toxic_pattern_extensions", toxic_pattern_extensions),
            ("gaming_insult_patterns", gaming_insult_patterns),
            ("streaming_conversation", streaming_conversation),
            ("everyday_gaming", everyday_gaming)
        ]:
            class_file = output_dir / f"{class_name}_samples.json"
            with open(class_file, 'w', encoding='utf-8') as f:
                json.dump(samples[:100], f, indent=2, ensure_ascii=False)  # Save first 100 for inspection
            logger.info(f"Sample {class_name} data saved to: {class_file}")
        
        logger.info("=== GENERATION COMPLETE ===")
        
    except Exception as e:
        logger.error(f"Error during generation: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main()
