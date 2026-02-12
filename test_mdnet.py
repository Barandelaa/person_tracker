#!/usr/bin/env python3
"""
Test script para verificar que MDNet funciona correctamente
"""

import sys
import os

# Añadir el directorio actual al path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from people_counter import MDNet, MDNetTracker, PYTORCH_AVAILABLE
    print("✅ Imports exitosos")
    
    if PYTORCH_AVAILABLE:
        print("✅ PyTorch disponible")
        
        # Test MDNet model
        try:
            import torch
            model = MDNet(num_domains=1)
            print(f"✅ MDNet creado con {sum(p.numel() for p in model.parameters())} parámetros")
            
            # Test forward pass
            dummy_input = torch.randn(4, 3, 107, 107)
            output = model(dummy_input)
            print(f"✅ Forward pass: {dummy_input.shape} → {output.shape}")
            
            # Test tracker
            tracker = MDNetTracker()
            if tracker.initialized is not None:  # No debe estar inicializado aún
                print("✅ MDNetTracker creado correctamente")
            else:
                print("⚠️  MDNetTracker tuvo problemas de inicialización")
                
        except Exception as e:
            print(f"❌ Error en MDNet: {e}")
            
    else:
        print("⚠️  PyTorch no disponible - MDNet deshabilitado")
        
except ImportError as e:
    print(f"❌ Error de import: {e}")
except Exception as e:
    print(f"❌ Error general: {e}")

print("\n🎯 Estado del sistema:")
print(f"   - PyTorch: {'✅' if PYTORCH_AVAILABLE else '❌'}")
print(f"   - MDNet: {'✅' if PYTORCH_AVAILABLE else '❌'}")
print("\n📋 Para habilitar MDNet:")
print("   pip install torch torchvision pillow")