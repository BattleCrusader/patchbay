.global _start
_start:
	mov x0, #1
	adrp x1, msg@PAGE
	add x1, x1, msg@PAGEOFF
	mov x2, #3
	mov x8, #64
	svc #0
	mov x0, #0
	mov x8, #93
	svc #0
.data
msg: .ascii "hi\n"
