/*
 * macos_vision_ocr.m
 *
 * Lightweight native macOS OCR utility using Apple's Vision framework
 * (VNRecognizeTextRequest) and PDFKit. Accepts a PDF or image file path,
 * renders each PDF page to a raster image at 200 DPI, performs accurate OCR,
 * preserves 1-indexed page numbers, and emits JSON to stdout.
 */

#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <PDFKit/PDFKit.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>

static NSString *recognizeTextInCGImage(CGImageRef cgImage) {
    if (!cgImage) {
        return @"";
    }

    __block NSMutableArray<NSDictionary *> *items = [NSMutableArray array];
    __block NSError *ocrError = nil;

    VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc]
        initWithCompletionHandler:^(VNRequest *req, NSError *err) {
            if (err) {
                ocrError = err;
                return;
            }
            for (VNRecognizedTextObservation *obs in req.results) {
                VNRecognizedText *top = [[obs topCandidates:1] firstObject];
                if (!top || top.string.length == 0) {
                    continue;
                }
                CGRect box = obs.boundingBox;
                // Vision coordinates have origin at bottom-left; store y from top.
                double topY = 1.0 - (box.origin.y + box.size.height);
                [items addObject:@{
                    @"text": top.string,
                    @"x": @(box.origin.x),
                    @"y": @(topY),
                    @"h": @(box.size.height)
                }];
            }
        }];

    request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
    request.usesLanguageCorrection = YES;
    request.recognitionLanguages = @[@"en-US"];

    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc]
        initWithCGImage:cgImage
                options:@{}];
    NSError *performError = nil;
    [handler performRequests:@[request] error:&performError];

    if (performError) {
        fprintf(stderr, "Vision performError: %s\n", [[performError localizedDescription] UTF8String]);
    }
    if (ocrError) {
        fprintf(stderr, "Vision ocrError: %s\n", [[ocrError localizedDescription] UTF8String]);
    }
    if (performError || ocrError || items.count == 0) {
        return @"";
    }

    // Sort top-to-bottom first
    [items sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
        double ya = [a[@"y"] doubleValue];
        double yb = [b[@"y"] doubleValue];
        if (ya < yb) return NSOrderedAscending;
        if (ya > yb) return NSOrderedDescending;
        return NSOrderedSame;
    }];

    // Group items that sit on the same horizontal line, then sort left-to-right
    NSMutableArray<NSMutableArray<NSDictionary *> *> *lines = [NSMutableArray array];
    for (NSDictionary *item in items) {
        double y = [item[@"y"] doubleValue];
        double h = MAX([item[@"h"] doubleValue], 0.012);
        NSMutableArray *lastLine = [lines lastObject];
        if (lastLine) {
            double refY = [lastLine[0][@"y"] doubleValue];
            if (fabs(y - refY) <= h * 0.65) {
                [lastLine addObject:item];
                continue;
            }
        }
        [lines addObject:[NSMutableArray arrayWithObject:item]];
    }

    NSMutableArray<NSString *> *outputLines = [NSMutableArray array];
    for (NSMutableArray<NSDictionary *> *line in lines) {
        [line sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
            double xa = [a[@"x"] doubleValue];
            double xb = [b[@"x"] doubleValue];
            if (xa < xb) return NSOrderedAscending;
            if (xa > xb) return NSOrderedDescending;
            return NSOrderedSame;
        }];
        NSMutableArray<NSString *> *parts = [NSMutableArray array];
        for (NSDictionary *item in line) {
            [parts addObject:item[@"text"]];
        }
        [outputLines addObject:[parts componentsJoinedByString:@" "]];
    }

    return [outputLines componentsJoinedByString:@"\n"];
}

static CGImageRef renderPDFPageToCGImage(PDFPage *page, CGFloat dpi) {
    CGRect bounds = [page boundsForBox:kPDFDisplayBoxMediaBox];
    CGFloat scale = dpi / 72.0;
    size_t width = (size_t)MAX(1.0, round(bounds.size.width * scale));
    size_t height = (size_t)MAX(1.0, round(bounds.size.height * scale));

    CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        NULL, width, height, 8, width * 4, colorSpace,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
    );
    CGColorSpaceRelease(colorSpace);

    if (!ctx) {
        return NULL;
    }

    // Fill with white background
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, width, height));

    CGContextSaveGState(ctx);
    CGContextScaleCTM(ctx, scale, scale);
    CGContextTranslateCTM(ctx, -bounds.origin.x, -bounds.origin.y);
    [page drawWithBox:kPDFDisplayBoxMediaBox toContext:ctx];
    CGContextRestoreGState(ctx);

    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    return img;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "Usage: macos_vision_ocr <path-to-pdf-or-image>\n");
            return 1;
        }

        NSString *path = [NSString stringWithUTF8String:argv[1]];
        NSURL *url = [NSURL fileURLWithPath:path];
        NSString *ext = [[path pathExtension] lowercaseString];

        NSMutableArray<NSDictionary *> *pages = [NSMutableArray array];

        if ([ext isEqualToString:@"pdf"]) {
            PDFDocument *doc = [[PDFDocument alloc] initWithURL:url];
            if (!doc) {
                fprintf(stderr, "Failed to open PDF: %s\n", argv[1]);
                return 2;
            }
            NSUInteger count = doc.pageCount;
            for (NSUInteger i = 0; i < count; i++) {
                PDFPage *page = [doc pageAtIndex:i];
                CGImageRef cgImage = renderPDFPageToCGImage(page, 200.0);
                NSString *text = recognizeTextInCGImage(cgImage);
                if (cgImage) {
                    CGImageRelease(cgImage);
                }
                [pages addObject:@{
                    @"page_number": @(i + 1),
                    @"text": text ?: @""
                }];
            }
        } else {
            CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
            if (!src) {
                fprintf(stderr, "Failed to open image: %s\n", argv[1]);
                return 3;
            }
            CGImageRef cgImage = CGImageSourceCreateImageAtIndex(src, 0, NULL);
            CFRelease(src);
            NSString *text = recognizeTextInCGImage(cgImage);
            if (cgImage) {
                CGImageRelease(cgImage);
            }
            [pages addObject:@{
                @"page_number": @(1),
                @"text": text ?: @""
            }];
        }

        NSError *jsonErr = nil;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:pages
                                                           options:0
                                                             error:&jsonErr];
        if (jsonErr || !jsonData) {
            fprintf(stderr, "Failed to serialize OCR output\n");
            return 4;
        }

        NSString *jsonStr = [[NSString alloc] initWithData:jsonData
                                                  encoding:NSUTF8StringEncoding];
        printf("%s\n", [jsonStr UTF8String]);
    }
    return 0;
}
