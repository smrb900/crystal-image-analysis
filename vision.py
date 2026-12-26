'''Synthetic, independently generated image-analysis benchmark.'''
from collections import defaultdict
from math import sqrt
import random
from statistics import mean
SIZE=48
CLASSES=('circle','needle','rectangle','diffuse')

def synthesize(label, rng):
    cx,cy=rng.uniform(18,30),rng.uniform(18,30)
    r=rng.uniform(7,11)
    pixels,mask=[],[]
    for y in range(SIZE):
        for x in range(SIZE):
            dx,dy=x-cx,y-cy
            if label=='circle':
                inside=dx*dx+dy*dy<=r*r
            elif label=='needle':
                inside=(dx/(1.6*r))**2+(dy/(.34*r))**2<=1
            elif label=='rectangle':
                inside=abs(dx)<=r and abs(dy)<=.8*r
            else:
                inside=(dx/(1.2*r))**2+(dy/r)**2<=1
            intensity=(.66 if label=='diffuse' else .89) if inside else .13
            pixels.append(max(0,min(1,intensity+rng.gauss(0,.1))))
            mask.append(inside)
    return pixels,mask

def segment(pixels):
    threshold = {i for i,v in enumerate(pixels) if v >= .43}
    largest = set()
    # Keep the largest four-connected component to reject isolated noise.
    while threshold:
        start = threshold.pop()
        component = {start}
        queue = [start]
        while queue:
            i = queue.pop()
            x, y = i % SIZE, i // SIZE
            for j in ([i-1] if x else []) + ([i+1] if x<SIZE-1 else []) + ([i-SIZE] if y else []) + ([i+SIZE] if y<SIZE-1 else []):
                if j in threshold:
                    threshold.remove(j)
                    component.add(j)
                    queue.append(j)
        if len(component) > len(largest):
            largest = component
    return [i in largest for i in range(len(pixels))]

def describe(pixels,pred):
    foreground=[i for i,on in enumerate(pred) if on]
    if not foreground:
        return (0.,0.,0.,0.)
    xs=[i%SIZE for i in foreground]
    ys=[i//SIZE for i in foreground]
    width,height=max(xs)-min(xs)+1,max(ys)-min(ys)+1
    return (len(foreground)/(SIZE*SIZE),len(foreground)/(width*height),
            min(width,height)/max(width,height),mean(pixels[i] for i in foreground))

def iou(a,b):
    denominator=sum(x or y for x,y in zip(a,b))
    return sum(x and y for x,y in zip(a,b))/denominator if denominator else 1.0

def make_examples(count, seed):
    rng=random.Random(seed)
    for label in CLASSES:
        for _ in range(count):
            pixels,actual=synthesize(label,rng)
            predicted=segment(pixels)
            yield label,describe(pixels,predicted),iou(actual,predicted)

def main():
    groups=defaultdict(list)
    for label,features,_ in make_examples(60,31):
        groups[label].append(features)
    centers={label:tuple(mean(col) for col in zip(*features)) for label,features in groups.items()}
    test=list(make_examples(40,77))
    correct=0
    for true,features,_ in test:
        predicted=min(centers,key=lambda label:sum((a-b)**2 for a,b in zip(centers[label],features)))
        correct += predicted==true
    print(f'Independent synthetic test images: {len(test)}')
    print(f'Classification accuracy: {correct/len(test):.1%}')
    print(f'Mean segmentation IoU: {mean(row[2] for row in test):.3f}')

if __name__=='__main__':
    main()
