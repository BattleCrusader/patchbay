.global _main
.text
_main:
	stp x29, x30, [sp, #-16]!
	adrp x0, msg@PAGE
	add x0, x0, msg@PAGEOFF
	bl _puts
	mov w0, #0
	ldp x29, x30, [sp], #16
	ret
.data
msg: .asciz "hi"
