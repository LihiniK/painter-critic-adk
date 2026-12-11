"""Canvas management and 30 parameter-driven pixel drawing tools.

Reconstructed from the V3 notebook implementation discussed in the chat.
"""
import io
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageColor, ImageFilter, ImageEnhance


class Canvas:
    """Manage a 200 x 200 RGB canvas, snapshots and drawing budgets."""
    def __init__(self, width=200, height=200, supersampling=3):
        self.width = width
        self.height = height
        self.scale = supersampling
        self.tool_usage = Counter()
        self.round_history = []
        self.reset()

    def reset(self, color="white"):
        self.image = Image.new("RGB", (self.width, self.height), self.validate_color(color))
        self.round_number = 0
        self.operation_budget = 0
        self.operation_count = 0
        self.total_operations = 0
        self.tool_usage.clear()
        self.round_history.clear()

    def validate_color(self, color):
        return ImageColor.getcolor(color, "RGB")

    def validate_point(self, x, y):
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError(f"Invalid coordinate: ({x}, {y}). Coordinates must be within the canvas (0 to {self.width-1}, 0 to {self.height-1}).")
        return int(x), int(y)

    def validate_points(self, points, minimum=2):
        if len(points) < minimum:
            raise ValueError(f"At least {minimum} points required.")
        return [self.validate_point(x, y) for x, y in points]

    def validate_region(self, x1, y1, x2, y2):
        self.validate_point(x1, y1)
        self.validate_point(x2, y2)
        if x1 > x2 or y1 > y2:
            raise ValueError("Invalid rectangular region.")
        return int(x1), int(y1), int(x2), int(y2)

    def begin_round(self, round_number, budget):
        self.round_number = round_number
        self.operation_budget = budget
        self.operation_count = 0
        self.round_history = []

    @property
    def remaining_attempts(self):
        return max(0, self.operation_budget - self.operation_count)

    def snapshot(self):
        return self.image.copy()

    def restore(self, snapshot):
        if snapshot.size != (self.width, self.height):
            raise ValueError("Snapshot size mismatch.")
        self.image = snapshot.convert("RGB").copy()

    def changed_pixels(self, previous_image):
        return int(np.count_nonzero(np.any(np.asarray(previous_image) != np.asarray(self.image), axis=2)))

    def blend_overlay(self, overlay):
        if overlay.size != self.image.size:
            raise ValueError("Overlay size mismatch.")
        self.image = Image.alpha_composite(self.image.convert("RGBA"), overlay.convert("RGBA")).convert("RGB")

    def create_layer(self):
        return Image.new("RGBA", (self.width*self.scale, self.height*self.scale), (0, 0, 0, 0))

    def composite_layer(self, layer):
        self.blend_overlay(layer.resize((self.width, self.height), Image.Resampling.LANCZOS))

    def scale_point(self, x, y):
        return int(round(x*self.scale)), int(round(y*self.scale))

    def scale_points(self, points):
        return [self.scale_point(x, y) for x, y in points]

    def execute_operation(self, tool_name, operation):
        if self.remaining_attempts <= 0:
            return {"status": "budget_exhausted", "message": "Drawing budget reached. Inspect the canvas and finish this round.", "remaining_attempts": 0}
        self.operation_count += 1
        self.total_operations += 1
        self.tool_usage[tool_name] += 1
        previous = self.snapshot()
        try:
            operation()
            if self.image.size != (self.width, self.height) or self.image.mode != "RGB":
                raise ValueError("Canvas resolution or mode was modified.")
            changed = self.changed_pixels(previous)
            result = {"status": "success" if changed else "no_change", "tool": tool_name,
                      "changed_pixels": changed, "changed_percentage": round(100*changed/(self.width*self.height), 2),
                      "remaining_attempts": self.remaining_attempts}
        except Exception as error:
            self.restore(previous)
            result = {"status": "error", "tool": tool_name, "message": str(error), "remaining_attempts": self.remaining_attempts}
        self.round_history.append(result)
        return result

    def to_image_part(self):
        from google.genai import types
        buffer = io.BytesIO()
        self.image.save(buffer, format="PNG")
        return types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png")

    def save(self, filepath):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(filepath, format="PNG")
        return filepath

    def show(self):
        from IPython.display import display
        display(self.image.copy())


class DrawingTools:
    """All drawing operations execute transactionally through Canvas."""
    def __init__(self, canvas):
        self.canvas = canvas
        self.width, self.height = canvas.width, canvas.height
        self.yy, self.xx = np.mgrid[0:self.height, 0:self.width]

    def _execute(self, name, operation):
        return self.canvas.execute_operation(name, operation)

    def _rgb(self, color):
        return self.canvas.validate_color(color)

    def _check(self, condition, message):
        if not condition:
            raise ValueError(message)

    def _opacity(self, value):
        self._check(0 <= value <= 1, "Opacity must be between 0 and 1.")
        return int(value*255)

    def _region(self, x1, y1, x2, y2):
        return self.canvas.validate_region(x1, y1, x2, y2)

    def _box(self, x1, y1, x2, y2):
        x1, y1, x2, y2 = self._region(x1, y1, x2, y2)
        return x1, y1, x2+1, y2+1

    def _render(self, operation):
        layer = self.canvas.create_layer()
        operation(ImageDraw.Draw(layer), self.canvas.scale)
        self.canvas.composite_layer(layer)

    def _points(self, points, minimum=2):
        return self.canvas.scale_points(self.canvas.validate_points(points, minimum))

    def _blend_mask(self, color, alpha):
        overlay = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        overlay[..., :3] = self._rgb(color)
        overlay[..., 3] = (np.clip(alpha, 0, 1)*255).astype(np.uint8)
        self.canvas.blend_overlay(Image.fromarray(overlay))

    def _spline(self, points, closed=False, samples=20):
        pts = np.asarray(points, dtype=float)
        pts = np.vstack([pts[-1], pts, pts[0], pts[1]]) if closed else np.vstack([pts[0], pts, pts[-1]])
        result = []
        for i in range(len(pts)-3):
            p0, p1, p2, p3 = pts[i:i+4]
            for t in np.linspace(0, 1, samples):
                p = 0.5*(2*p1+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t**2+(-p0+3*p1-3*p2+p3)*t**3)
                result.append(tuple(p))
        return result

    def _gradient(self, width, height, start_color, end_color, direction):
        c1 = np.asarray(self._rgb(start_color), dtype=float)
        c2 = np.asarray(self._rgb(end_color), dtype=float)
        if direction == "vertical":
            t = np.linspace(0, 1, height)[:, None, None]
        elif direction == "horizontal":
            t = np.linspace(0, 1, width)[None, :, None]
        else:
            raise ValueError("Direction must be vertical or horizontal.")
        return np.broadcast_to((1-t)*c1+t*c2, (height, width, 3)).astype(np.uint8)

    # A. Basic geometry (1-6)
    def fill_canvas(self, color: str) -> dict:
        """Fill the entire canvas. Only permitted in round 1."""
        def operation():
            self._check(self.canvas.round_number == 1, "Full canvas clearing is only allowed in round 1.")
            self.canvas.image.paste(self._rgb(color), (0, 0, self.width, self.height))
        return self._execute("fill_canvas", operation)

    def draw_line(self, x1: int, y1: int, x2: int, y2: int, color: str, width: int = 1) -> dict:
        """Draw an antialiased straight line between two points."""
        def operation():
            points = self._points([[x1,y1],[x2,y2]])
            self._check(1 <= width <= 30, "Invalid width.")
            self._render(lambda d,s: d.line(points, fill=self._rgb(color), width=width*s))
        return self._execute("draw_line", operation)

    def draw_rectangle(self, x1: int, y1: int, x2: int, y2: int, color: str) -> dict:
        """Draw a filled rectangular region."""
        def operation():
            box = self._region(x1,y1,x2,y2)
            self._render(lambda d,s: d.rectangle(tuple(v*s for v in box), fill=self._rgb(color)))
        return self._execute("draw_rectangle", operation)

    def draw_circle(self, x: int, y: int, radius: int, color: str) -> dict:
        """Draw a filled antialiased circle."""
        def operation():
            self.canvas.validate_point(x,y)
            self._check(1 <= radius <= 200, "Invalid radius.")
            self._render(lambda d,s: d.ellipse(((x-radius)*s,(y-radius)*s,(x+radius)*s,(y+radius)*s),fill=self._rgb(color)))
        return self._execute("draw_circle", operation)

    def draw_ellipse(self, x1: int, y1: int, x2: int, y2: int, color: str) -> dict:
        """Draw a filled antialiased ellipse."""
        def operation():
            box = self._region(x1,y1,x2,y2)
            self._render(lambda d,s: d.ellipse(tuple(v*s for v in box), fill=self._rgb(color)))
        return self._execute("draw_ellipse", operation)

    def draw_polygon(self, points: list[list[int]], color: str) -> dict:
        """Draw a filled polygon using at least three vertices."""
        def operation():
            vertices = self._points(points,3)
            self._render(lambda d,s: d.polygon(vertices,fill=self._rgb(color)))
        return self._execute("draw_polygon", operation)

    # B. Curves and organic shapes (7-12)
    def draw_polyline(self, points: list[list[int]], color: str, width: int = 2) -> dict:
        """Draw connected line segments with smooth joints."""
        def operation():
            vertices = self._points(points)
            self._check(1 <= width <= 30, "Invalid width.")
            self._render(lambda d,s: d.line(vertices,fill=self._rgb(color),width=width*s,joint="curve"))
        return self._execute("draw_polyline",operation)

    def draw_bezier_curve(self, points: list[list[int]], color: str, width: int = 2) -> dict:
        """Draw a cubic Bezier curve from exactly four points."""
        def operation():
            self._check(len(points)==4,"Exactly four points required.")
            self._check(1<=width<=30,"Invalid width.")
            p0,p1,p2,p3 = np.asarray(self.canvas.validate_points(points,4),dtype=float)
            curve=[]
            for t in np.linspace(0,1,150):
                p=(1-t)**3*p0+3*(1-t)**2*t*p1+3*(1-t)*t**2*p2+t**3*p3
                curve.append(tuple(p))
            scaled=self.canvas.scale_points(curve)
            self._render(lambda d,s: d.line(scaled,fill=self._rgb(color),width=width*s))
        return self._execute("draw_bezier_curve",operation)

    def draw_spline(self, points: list[list[int]], color: str, width: int = 2) -> dict:
        """Draw a smooth curve through three or more points."""
        def operation():
            self._check(1<=width<=30,"Invalid width.")
            scaled=self.canvas.scale_points(self._spline(self.canvas.validate_points(points,3)))
            self._render(lambda d,s: d.line(scaled,fill=self._rgb(color),width=width*s))
        return self._execute("draw_spline",operation)

    def draw_filled_smooth_path(self, points: list[list[int]], color: str) -> dict:
        """Draw a closed organic shape with smooth boundaries."""
        def operation():
            scaled=self.canvas.scale_points(self._spline(self.canvas.validate_points(points,3),closed=True))
            self._render(lambda d,s: d.polygon(scaled,fill=self._rgb(color)))
        return self._execute("draw_filled_smooth_path",operation)

    def draw_arc(self, x1: int, y1: int, x2: int, y2: int, start_angle: float, end_angle: float, color: str, width: int = 2) -> dict:
        """Draw an elliptical arc between two angles in degrees."""
        def operation():
            box=self._region(x1,y1,x2,y2)
            self._check(1<=width<=30,"Invalid width.")
            self._render(lambda d,s: d.arc(tuple(v*s for v in box),start=start_angle,end=end_angle,fill=self._rgb(color),width=width*s))
        return self._execute("draw_arc",operation)

    def draw_rounded_rectangle(self, x1: int, y1: int, x2: int, y2: int, radius: int, color: str) -> dict:
        """Draw a filled rectangle with rounded corners."""
        def operation():
            box=self._region(x1,y1,x2,y2)
            self._check(radius>=0,"Invalid radius.")
            self._render(lambda d,s: d.rounded_rectangle(tuple(v*s for v in box),radius=radius*s,fill=self._rgb(color)))
        return self._execute("draw_rounded_rectangle",operation)

    # C. Lighting and colour blending (13-18)
    def draw_linear_gradient(self, x1: int, y1: int, x2: int, y2: int, start_color: str, end_color: str, direction: str = "vertical") -> dict:
        """Fill a region with a vertical or horizontal gradient."""
        def operation():
            self._region(x1,y1,x2,y2)
            if self.canvas.round_number>1:
                self._check((x2-x1+1)*(y2-y1+1)<self.width*self.height,"Do not replace the entire canvas.")
            gradient=self._gradient(x2-x1+1,y2-y1+1,start_color,end_color,direction)
            self.canvas.image.paste(Image.fromarray(gradient),(x1,y1))
        return self._execute("draw_linear_gradient",operation)

    def draw_radial_gradient(self, x: int, y: int, radius: int, inner_color: str, outer_color: str) -> dict:
        """Draw a circular gradient from center to edge."""
        def operation():
            self.canvas.validate_point(x,y)
            self._check(radius>0,"Invalid radius.")
            distance=np.hypot(self.xx-x,self.yy-y)
            t=np.clip(distance/radius,0,1)[...,None]
            c1,c2=np.asarray(self._rgb(inner_color)),np.asarray(self._rgb(outer_color))
            gradient=((1-t)*c1+t*c2).astype(np.uint8)
            alpha=Image.fromarray((np.clip(radius-distance,0,1)*255).astype(np.uint8))
            self.canvas.image.paste(Image.fromarray(gradient),(0,0),alpha)
        return self._execute("draw_radial_gradient",operation)

    def draw_transparent_polygon(self, points: list[list[int]], color: str, opacity: float = 0.4) -> dict:
        """Blend an antialiased transparent polygon onto the canvas."""
        def operation():
            vertices=self._points(points,3)
            rgba=(*self._rgb(color),self._opacity(opacity))
            self._render(lambda d,s: d.polygon(vertices,fill=rgba))
        return self._execute("draw_transparent_polygon",operation)

    def draw_soft_brush(self, points: list[list[int]], radius: int, color: str, opacity: float = 0.5) -> dict:
        """Paint continuous soft strokes through supplied points."""
        def operation():
            pts=self.canvas.validate_points(points,1)
            self._check(1<=radius<=100,"Invalid radius.")
            self._opacity(opacity)
            alpha=np.zeros((self.height,self.width))
            samples=[pts[0]]
            for p1,p2 in zip(pts[:-1],pts[1:]):
                n=max(2,math.ceil(math.dist(p1,p2)/max(1,radius/3)))
                samples.extend(np.linspace(p1,p2,n))
            for x,y in samples:
                distance=np.hypot(self.xx-x,self.yy-y)
                falloff=np.clip(1-distance/radius,0,1)**2
                alpha=np.maximum(alpha,falloff*opacity)
            self._blend_mask(color,alpha)
        return self._execute("draw_soft_brush",operation)

    def draw_glow(self, x: int, y: int, radius: int, color: str, intensity: float = 0.7) -> dict:
        """Apply a soft Gaussian light glow around a position."""
        def operation():
            self.canvas.validate_point(x,y)
            self._check(radius>0,"Invalid radius.")
            self._opacity(intensity)
            d2=(self.xx-x)**2+(self.yy-y)**2
            self._blend_mask(color,intensity*np.exp(-d2/(2*(radius/3)**2)))
        return self._execute("draw_glow",operation)

    def draw_shaded_polygon(self, points: list[list[int]], light_color: str, dark_color: str, angle: float = 45) -> dict:
        """Fill a polygon with directional gradient shading."""
        def operation():
            vertices=self._points(points,3)
            scale=self.canvas.scale
            mask=Image.new("L",(self.width*scale,self.height*scale),0)
            ImageDraw.Draw(mask).polygon(vertices,fill=255)
            mask=mask.resize((self.width,self.height),Image.Resampling.LANCZOS)
            active=np.asarray(mask)>127
            self._check(np.any(active),"Empty polygon.")
            theta=math.radians(angle)
            projection=self.xx*math.cos(theta)+self.yy*math.sin(theta)
            low,high=projection[active].min(),projection[active].max()
            t=np.clip((projection-low)/max(high-low,1e-8),0,1)[...,None]
            c1,c2=np.asarray(self._rgb(light_color)),np.asarray(self._rgb(dark_color))
            self.canvas.image.paste(Image.fromarray(((1-t)*c1+t*c2).astype(np.uint8)),(0,0),mask)
        return self._execute("draw_shaded_polygon",operation)

    # D. Textures and details (19-22)
    def add_noise_texture(self, x1: int, y1: int, x2: int, y2: int, strength: float = 4.0, seed: int = 42) -> dict:
        """Add subtle brightness variation inside a region."""
        def operation():
            box=self._box(x1,y1,x2,y2)
            self._check(0<strength<=12,"Use subtle noise strength between 0 and 12.")
            pixels=np.asarray(self.canvas.image.crop(box),dtype=float)
            noise=np.random.default_rng(seed).normal(0,strength,size=(*pixels.shape[:2],1))
            self.canvas.image.paste(Image.fromarray(np.clip(pixels+noise,0,255).astype(np.uint8)),(x1,y1))
        return self._execute("add_noise_texture",operation)

    def draw_scatter_points(self, x1: int, y1: int, x2: int, y2: int, count: int, color: str, min_radius: int = 0, max_radius: int = 1, opacity: float = 0.7, seed: int = 42) -> dict:
        """Scatter small particles, stars or highlights in a region."""
        def operation():
            self._box(x1,y1,x2,y2)
            self._check(1<=count<=1000,"Invalid count.")
            self._check(0<=min_radius<=max_radius<=10,"Invalid radius.")
            self._opacity(opacity)
            rng=random.Random(seed)
            overlay=Image.new("RGBA",(x2-x1+1,y2-y1+1))
            d=ImageDraw.Draw(overlay)
            rgb=self._rgb(color)
            for _ in range(count):
                x,y=rng.randint(0,overlay.width-1),rng.randint(0,overlay.height-1)
                r=rng.randint(min_radius,max_radius)
                alpha=int(opacity*255*rng.uniform(0.3,1))
                d.ellipse((x-r,y-r,x+r,y+r),fill=(*rgb,alpha))
            full=Image.new("RGBA",self.canvas.image.size)
            full.paste(overlay,(x1,y1))
            self.canvas.blend_overlay(full)
        return self._execute("draw_scatter_points",operation)

    def draw_texture_strokes(self, x1: int, y1: int, x2: int, y2: int, count: int, color: str, min_length: int = 2, max_length: int = 12, angle: float = 0, angle_variation: float = 8, opacity: float = 0.3, seed: int = 42) -> dict:
        """Draw fine directional strokes for natural surface texture."""
        def operation():
            self._region(x1,y1,x2,y2)
            self._check(1<=count<=1000,"Invalid count.")
            self._check(1<=min_length<=max_length<=100,"Invalid length.")
            self._opacity(opacity)
            rng=random.Random(seed)
            overlay=Image.new("RGBA",(x2-x1+1,y2-y1+1))
            d=ImageDraw.Draw(overlay)
            rgb=self._rgb(color)
            for _ in range(count):
                x,y=rng.randint(0,overlay.width-1),rng.randint(0,overlay.height-1)
                length=rng.randint(min_length,max_length)
                theta=math.radians(angle+rng.uniform(-angle_variation,angle_variation))
                end=(x+length*math.cos(theta),y+length*math.sin(theta))
                alpha=int(opacity*255*rng.uniform(0.3,1))
                d.line([(x,y),end],fill=(*rgb,alpha),width=1)
            full=Image.new("RGBA",self.canvas.image.size)
            full.paste(overlay,(x1,y1))
            self.canvas.blend_overlay(full)
        return self._execute("draw_texture_strokes",operation)

    def draw_stippling(self, x1: int, y1: int, x2: int, y2: int, color: str, density: float = 0.15, opacity: float = 0.3, direction: str = "uniform", seed: int = 42) -> dict:
        """Apply fine pixel dots with optional directional density."""
        def operation():
            self._region(x1,y1,x2,y2)
            self._check(0<=density<=1,"Invalid density.")
            self._opacity(opacity)
            w,h=x2-x1+1,y2-y1+1
            if direction=="horizontal":
                probability=np.linspace(0,density,w)[None,:]
            elif direction=="vertical":
                probability=np.linspace(0,density,h)[:,None]
            elif direction=="uniform":
                probability=density
            else:
                raise ValueError("Invalid direction.")
            mask=np.random.default_rng(seed).random((h,w))<probability
            alpha=np.zeros((self.height,self.width))
            alpha[y1:y2+1,x1:x2+1]=mask*opacity
            self._blend_mask(color,alpha)
        return self._execute("draw_stippling",operation)

    # E. Atmospheric effects (23-25)
    def draw_gradient_ribbon(self, points: list[list[int]], ribbon_height: int, color: str, opacity: float = 0.8, fade_direction: str = "up", softness: float = 1.0, seed: int = 42) -> dict:
        """Draw a luminous curved ribbon with fading transparency. fade_direction must be 'up' or 'down'."""
        def operation():
            pts=self.canvas.validate_points(points,3)
            self._check(1<=ribbon_height<=100,"Invalid ribbon height.")
            self._check(fade_direction in ["up","down"],"Invalid fade direction. Use 'up' or 'down'.")
            self._check(0<=softness<=8,"Invalid softness.")
            self._opacity(opacity)
            curve=self._spline(pts,samples=35)
            mask=Image.new("L",self.canvas.image.size)
            d=ImageDraw.Draw(mask)
            sign=-1 if fade_direction=="up" else 1
            for offset in range(ribbon_height-1,-1,-1):
                alpha=int(255*opacity*(1-offset/ribbon_height)**1.5)
                d.line([(x,y+sign*offset) for x,y in curve],fill=alpha,width=2)
            columns=np.random.default_rng(seed).uniform(0.75,1.0,self.width)
            values=np.asarray(mask,dtype=float)*columns[None,:]
            mask=Image.fromarray(values.astype(np.uint8)).filter(ImageFilter.GaussianBlur(softness))
            self._blend_mask(color,np.asarray(mask)/255.0)
        return self._execute("draw_gradient_ribbon",operation)

    def blur_region(self, x1: int, y1: int, x2: int, y2: int, radius: float = 1.0) -> dict:
        """Soften a local region using Gaussian blur."""
        def operation():
            box=self._box(x1,y1,x2,y2)
            self._check(0<radius<=8,"Invalid blur radius.")
            self.canvas.image.paste(self.canvas.image.crop(box).filter(ImageFilter.GaussianBlur(radius)),(x1,y1))
        return self._execute("blur_region",operation)

    def draw_reflection(self, source_x1: int, source_y1: int, source_x2: int, source_y2: int, target_x1: int, target_y1: int, target_x2: int, target_y2: int, opacity: float = 0.4, blur_radius: float = 1.0, distortion: float = 1.5) -> dict:
        """Reflect an existing region with fading opacity and ripples."""
        def operation():
            source_box=self._box(source_x1,source_y1,source_x2,source_y2)
            self._region(target_x1,target_y1,target_x2,target_y2)
            self._opacity(opacity)
            self._check(0<=blur_radius<=8,"Invalid blur radius.")
            self._check(0<=distortion<=10,"Invalid distortion.")
            w,h=target_x2-target_x1+1,target_y2-target_y1+1
            reflected=self.canvas.image.crop(source_box).transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((w,h),Image.Resampling.BICUBIC)
            pixels=np.array(reflected)
            for y in range(h):
                shift=int(distortion*math.sin(y*0.65))
                indices=np.clip(np.arange(w)-shift,0,w-1)
                pixels[y]=pixels[y,indices]
            reflected=Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(blur_radius))
            alpha=np.broadcast_to(np.linspace(opacity,0,h)[:,None],(h,w))
            self.canvas.image.paste(reflected,(target_x1,target_y1),Image.fromarray((alpha*255).astype(np.uint8)))
        return self._execute("draw_reflection",operation)

    # F. Procedural natural structures (26-27)
    def draw_conifer(self, x: int, y: int, height: int, width: int, foliage_color: str = "#173D35", snow_color: str = "#C4D8E5", snow_amount: float = 0.4, seed: int = 42) -> dict:
        """Draw a natural evergreen tree with layered branches. x and y specify the bottom center. Height and width are pixels. Snow amount ranges from 0 to 1."""
        def operation():
            self.canvas.validate_point(x,y)
            self._check(8<=height<=180,"Invalid tree height.")
            self._check(3<=width<=100,"Invalid tree width.")
            self._opacity(snow_amount)
            rng=random.Random(seed)
            foliage=np.array(self._rgb(foliage_color),dtype=float)
            snow=np.array(self._rgb(snow_color),dtype=float)
            def render(d,s):
                def point(px,py):
                    return round(px*s),round(py*s)
                top=y-height
                d.line([point(x,y),point(x,top+height*0.1)],fill=(64,51,42),width=max(1,int(width*0.05*s)))
                tiers=max(5,min(30,height//3))
                for i in reversed(range(tiers)):
                    t=(i+1)/tiers
                    cy=top+t*height*0.88
                    span=width*0.5*t**0.85
                    droop=height*0.055
                    for side in [-1,1]:
                        length=span*rng.uniform(0.8,1.15)
                        shade=rng.uniform(0.65,1.25)
                        if side==1:
                            shade*=1.08
                        color=tuple(np.clip(foliage*shade,0,255).astype(int))
                        vertices=[point(x,cy-height*0.05),point(x+side*length*0.45,cy),point(x+side*length,cy+droop),point(x+side*length*0.65,cy+droop*0.8),point(x+side*length*0.8,cy+droop*1.3),point(x,cy+droop*1.1)]
                        d.polygon(vertices,fill=color)
                        for _ in range(5):
                            u=rng.uniform(0.2,0.9)
                            bx,by=x+side*length*u,cy+droop*u
                            d.line([point(bx,by),point(bx+side*rng.uniform(1,3),by+rng.uniform(1,3))],fill=color,width=max(1,s//2))
                        if rng.random()<snow_amount:
                            snow_shade=tuple(np.clip(snow*rng.uniform(0.65,1),0,255).astype(int))
                            d.line([point(x,cy-height*0.015),point(x+side*length*0.45,cy),point(x+side*length*0.85,cy+droop*0.5)],fill=snow_shade,width=max(1,int(s*0.8)))
            self._render(render)
        return self._execute("draw_conifer",operation)

    def draw_terrain_ridge(self, points: list[list[int]], base_y: int, light_color: str = "#CADCEB", shadow_color: str = "#30445F", snow_color: str = "#E8F0F6", snow_amount: float = 0.45, roughness: float = 3.0, light_from: str = "right", seed: int = 42) -> dict:
        """Draw irregular mountain terrain with relief shading. Skyline points must have increasing x. Base_y is below all skyline points. Snow amount 0-1, roughness 0-10, light_from left or right."""
        def operation():
            pts=self.canvas.validate_points(points,3)
            self._check(0<=base_y<self.height,"Invalid terrain base.")
            self._check(all(pts[i][0]<pts[i+1][0] for i in range(len(pts)-1)),"Skyline points must be ordered left to right.")
            self._check(all(y<base_y for x,y in pts),"Ridge points must be above the base.")
            self._check(0<=roughness<=10,"Invalid roughness.")
            self._check(light_from in ["left","right"],"Invalid lighting direction.")
            self._opacity(snow_amount)
            rng=np.random.default_rng(seed)
            xs=np.arange(pts[0][0],pts[-1][0]+1)
            ridge=np.interp(xs,[p[0] for p in pts],[p[1] for p in pts])
            for spacing,amplitude in [(12,roughness),(5,roughness*0.45),(2,roughness*0.2)]:
                knots=np.arange(0,len(xs)+spacing,spacing)
                variation=rng.uniform(-amplitude,amplitude,len(knots))
                ridge+=np.interp(np.arange(len(xs)),knots,variation)
            ridge=np.clip(ridge,0,base_y-1)
            skyline=list(zip(xs.tolist(),ridge.tolist()))
            vertices=skyline+[(int(xs[-1]),base_y),(int(xs[0]),base_y)]
            scale=self.canvas.scale
            mask=Image.new("L",(self.width*scale,self.height*scale),0)
            ImageDraw.Draw(mask).polygon(self.canvas.scale_points(vertices),fill=255)
            mask=mask.resize((self.width,self.height),Image.Resampling.LANCZOS)
            slopes=np.gradient(ridge)
            slope_map=np.interp(np.arange(self.width),xs,slopes)
            ridge_map=np.interp(np.arange(self.width),xs,ridge)
            depth=np.clip((self.yy-ridge_map[None,:])/np.maximum(base_y-ridge_map[None,:],1),0,1)
            sign=1 if light_from=="right" else -1
            lighting=0.5+0.25*np.tanh(sign*slope_map[None,:])
            folds=0.08*np.sin(self.xx*0.18+self.yy*0.08)+0.05*np.sin(self.xx*0.42-self.yy*0.13)
            brightness=np.clip(lighting+folds-0.25*depth,0,1)
            c_light=np.array(self._rgb(light_color),dtype=float)
            c_shadow=np.array(self._rgb(shadow_color),dtype=float)
            c_snow=np.array(self._rgb(snow_color),dtype=float)
            terrain=c_shadow*(1-brightness[...,None])+c_light*brightness[...,None]
            snowline=snow_amount+0.08*np.sin(self.xx*0.21)+0.04*np.sin(self.xx*0.51)
            snow_weight=np.clip((snowline-depth)*5,0,1)*0.85
            shaded_snow=c_snow[None,None,:]*(0.65+0.35*brightness[...,None])
            terrain=terrain*(1-snow_weight[...,None])+shaded_snow*snow_weight[...,None]
            texture=rng.normal(0,1.8,(self.height,self.width,1))
            terrain=np.clip(terrain+texture,0,255).astype(np.uint8)
            self.canvas.image.paste(Image.fromarray(terrain),(0,0),mask)
        return self._execute("draw_terrain_ridge",operation)

    # G. Local image refinement (28-30)
    def adjust_brightness(self, x1: int, y1: int, x2: int, y2: int, factor: float = 1.1) -> dict:
        """Brighten or darken an existing image region."""
        def operation():
            box=self._box(x1,y1,x2,y2)
            self._check(0.3<=factor<=2,"Invalid brightness factor.")
            self.canvas.image.paste(ImageEnhance.Brightness(self.canvas.image.crop(box)).enhance(factor),(x1,y1))
        return self._execute("adjust_brightness",operation)

    def adjust_contrast(self, x1: int, y1: int, x2: int, y2: int, factor: float = 1.1) -> dict:
        """Adjust local contrast while retaining existing objects."""
        def operation():
            box=self._box(x1,y1,x2,y2)
            self._check(0.3<=factor<=2,"Invalid contrast factor.")
            self.canvas.image.paste(ImageEnhance.Contrast(self.canvas.image.crop(box)).enhance(factor),(x1,y1))
        return self._execute("adjust_contrast",operation)

    def apply_color_tint(self, x1: int, y1: int, x2: int, y2: int, color: str, opacity: float = 0.15) -> dict:
        """Blend a subtle color tint into an existing region."""
        def operation():
            box=self._box(x1,y1,x2,y2)
            self._opacity(opacity)
            region=self.canvas.image.crop(box)
            tint=Image.new("RGB",region.size,self._rgb(color))
            self.canvas.image.paste(Image.blend(region,tint,opacity),(x1,y1))
        return self._execute("apply_color_tint",operation)


TOOL_NAMES = (
    "fill_canvas", "draw_line", "draw_rectangle", "draw_circle", "draw_ellipse", "draw_polygon",
    "draw_polyline", "draw_bezier_curve", "draw_spline", "draw_filled_smooth_path", "draw_arc", "draw_rounded_rectangle",
    "draw_linear_gradient", "draw_radial_gradient", "draw_transparent_polygon", "draw_soft_brush", "draw_glow", "draw_shaded_polygon",
    "add_noise_texture", "draw_scatter_points", "draw_texture_strokes", "draw_stippling",
    "draw_gradient_ribbon", "blur_region", "draw_reflection", "draw_conifer", "draw_terrain_ridge",
    "adjust_brightness", "adjust_contrast", "apply_color_tint",
)


def create_drawing_tools(canvas):
    """Return the 30 bound methods exposed to the ADK Painter."""
    toolkit=DrawingTools(canvas)
    tools=[getattr(toolkit,name) for name in TOOL_NAMES]
    assert len(tools)==len(set(TOOL_NAMES))==30
    return tools
