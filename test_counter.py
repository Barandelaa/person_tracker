"""
Script de prueba para el sistema de conteo de personas
Genera un video sintético con personas moviéndose y prueba el contador
"""

import cv2
import numpy as np
from pathlib import Path


def create_test_video(output_path='test_people.mp4', duration_sec=10, fps=30):
    """
    Crea un video de prueba con círculos simulando personas
    
    Args:
        output_path: Ruta del video de salida
        duration_sec: Duración en segundos
        fps: Frames por segundo
    """
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Create "personas" (rectángulos verticales simulando personas)
    class Person:
        def __init__(self, start_y, speed, start_x=None):
            self.x = start_x if start_x else np.random.randint(50, width - 50)
            self.y = start_y
            self.speed = speed  # pixels per frame
            self.width = 40  # Ancho de la persona
            self.height = 100  # Alto de la persona (más alto que ancho)
            self.color = tuple(np.random.randint(100, 255, 3).tolist())
        
        def move(self):
            self.y += self.speed
            # Add some horizontal wandering
            self.x += np.random.randint(-2, 3)
            self.x = np.clip(self.x, self.width//2, width - self.width//2)
        
        def draw(self, frame):
            # Dibujar rectángulo vertical (silueta de persona)
            x1 = int(self.x - self.width // 2)
            y1 = int(self.y - self.height // 2)
            x2 = int(self.x + self.width // 2)
            y2 = int(self.y + self.height // 2)
            
            # Cuerpo principal
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.color, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
            
            # Cabeza (círculo arriba)
            head_y = y1 - 15
            cv2.circle(frame, (int(self.x), head_y), 12, self.color, -1)
            cv2.circle(frame, (int(self.x), head_y), 12, (255, 255, 255), 2)
    
    # Create people going in different directions
    people = []
    
    # People going down (5 persons)
    for i in range(5):
        start_frame = i * fps // 2  # Stagger appearances
        people.append({
            'person': Person(start_y=50, speed=2),
            'start_frame': start_frame,
            'active': False
        })
    
    # People going up (3 persons)
    for i in range(3):
        start_frame = i * fps + fps // 3
        people.append({
            'person': Person(start_y=height - 50, speed=-2),
            'start_frame': start_frame,
            'active': False
        })
    
    total_frames = duration_sec * fps
    
    print(f"Creating test video: {output_path}")
    print(f"Duration: {duration_sec}s @ {fps} FPS ({total_frames} frames)")
    print(f"People: 5 going down, 3 going up")
    
    for frame_idx in range(total_frames):
        # Create blank frame
        frame = np.ones((height, width, 3), dtype=np.uint8) * 50
        
        # Draw counting line (center)
        line_y = height // 2
        cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 2)
        cv2.putText(frame, "COUNTING LINE", (10, line_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Activate and move people
        for p in people:
            if frame_idx >= p['start_frame'] and not p['active']:
                p['active'] = True
            
            if p['active']:
                person = p['person']
                person.move()
                
                # Check if still in frame
                if 0 <= person.y <= height:
                    person.draw(frame)
        
        # Add frame number
        cv2.putText(frame, f"Frame: {frame_idx}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        writer.write(frame)
        
        # Show progress
        if (frame_idx + 1) % fps == 0:
            print(f"  Progress: {(frame_idx + 1) // fps}/{duration_sec}s")
    
    writer.release()
    print(f"✓ Test video created: {output_path}")
    print(f"\nNow run:")
    print(f"  python people_counter.py --input {output_path} --output result.mp4")
    print(f"\nExpected counts: DOWN=5, UP=3, TOTAL=8")


def check_dependencies():
    """Verifica que las dependencias están instaladas"""
    print("Checking dependencies...")
    
    try:
        import cv2
        print(f"✓ OpenCV version: {cv2.__version__}")
    except ImportError:
        print("✗ OpenCV not found. Install with: pip install opencv-python")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy version: {np.__version__}")
    except ImportError:
        print("✗ NumPy not found. Install with: pip install numpy")
        return False
    
    # Check if people_counter.py exists
    if Path('people_counter.py').exists():
        print("✓ people_counter.py found")
    else:
        print("✗ people_counter.py not found in current directory")
        return False
    
    return True


def main():
    """Script principal de prueba"""
    print("="*60)
    print("PEOPLE COUNTER - Test Script")
    print("="*60)
    print()
    
    # Check dependencies
    if not check_dependencies():
        print("\n✗ Missing dependencies. Please install them first.")
        return
    
    print("\n" + "="*60)
    print("Creating test video...")
    print("="*60)
    print()
    
    # Create test video
    create_test_video('test_people.mp4', duration_sec=15, fps=30)
    
    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print()
    print("1. Run the people counter on the test video:")
    print("   python people_counter.py --input test_people.mp4 --output result.mp4")
    print()
    print("2. Or try with your webcam:")
    print("   python people_counter.py")
    print()
    print("3. For help:")
    print("   python people_counter.py --help")
    print()
    print("Expected results for test video:")
    print("  - People counted DOWN: 5")
    print("  - People counted UP: 3")
    print("  - Total: 8")
    print()


if __name__ == '__main__':
    main()
