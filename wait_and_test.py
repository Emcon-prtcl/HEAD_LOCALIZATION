#!/usr/bin/env python
"""Attendre l'entraînement et tester automatiquement"""

import os
import time
import subprocess

def wait_for_training(timeout=3600):
    """Attendre que l'entraînement se termine"""
    print("[WAIT] Entraînement en cours...")
    
    start_time = time.time()
    last_size = 0
    
    while time.time() - start_time < timeout:
        if os.path.exists("best.pth"):
            size = os.path.getsize("best.pth")
            print(f"[OK] best.pth trouvé (size: {size/(1024**2):.1f} MB)")
            time.sleep(2)  # Attendre que le fichier soit fermé
            return True
        
        time.sleep(10)
    
    print("[TIMEOUT] Entraînement dépassé le timeout!")
    return False

def run_test():
    """Exécuter le test"""
    print("\n[TEST] Lancement du test du modèle...")
    result = subprocess.run(["python", "test_model.py"], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("[ERROR]", result.stderr)

def run_eval():
    """Exécuter l'évaluation"""
    print("\n[EVAL] Lancement de l'évaluation...")
    result = subprocess.run(["python", "eval_model.py"], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("[ERROR]", result.stderr)

if __name__ == "__main__":
    if wait_for_training():
        run_test()
        run_eval()
    else:
        print("[EXIT] Entraînement toujours en cours ou échoué")
